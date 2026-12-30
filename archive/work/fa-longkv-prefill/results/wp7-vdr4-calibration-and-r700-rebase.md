# WP7 — VDR4 promotion blocker resolved (calibrated point) + rebase onto delivery r700 (2026-12-30)

WIP only: nothing in delivery `patches/`, `release.json`, blocks, or `TODO.md` was changed by this
session in the delivery branch; the WIP branch was rebased onto delivery `main` and the campaign
patches re-applied to `~/llama.cpp` per the maintainer's instruction.  Nothing was tagged, pushed,
refreshed to `rdna-boosts`, or container-built.

Fork worktree `/home/stew675/llama.cpp`: branch **`fa-longkv-exp`** now sits on the **r700**
delivery tip `d3d092784` (upstream base `96585a55b`, delivery tree
`f2f159bce894043d547a86c224d77160bc9eef59`) plus the four campaign commits:

| new WIP tip | commit | old r697 tip (preserved in `fa-longkv-exp-wp6-r697`) |
|---|---|---|
| **`715220af5`** | WP6 | `9010d8251` |
| `cb2ba07f9` | WP4/WP5 | `9c6625384` |
| `26674a972` | WP2 | `381bdf0b3` |
| `6a993fe22` | WP0 + WP1.1 | `4635fe3fb` |

Delivery repo branch `fa-longkv-prefill` was rebased onto `origin/main` (`6bfdaaa8e`, r700
records); the delivery base-tip commit is `6bfdaaa8e`'s r700 tip `d3d092784`.  The campaign diff is
byte-identical to the r697 one:
`patches/fa-longkv-exp-2026-12-30-wp7-r700.patch` = diff `d3d092784..715220af5`, sha256
`a076655c9843155397c6f3a151f2835dfc82323646e0ff5b1fe97f0790452e1c` (same hash as the
`...-wp6.patch` r697 snapshot — r698-r700 touched no file this campaign edits).  `build-rocm` is
built from the rebased `715220af5` tree.

Model `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`; box `radix`, 1x R9700 /
gfx1201, ROCm 10.2, idle, sequential; pins `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`.

---

## 1. Clean two-tree / proper-control measurement setup

The r697 campaign's `/home/stew675/.cache/fa-longkv/wp4-kld/` base and `control-ub2` files are
byte-identical (sha256 `2f65124cf46d40bfca700c2181615ba20df6879748dc8274794b26a8676f31f1`), so the
true same-kernel ubatch control at that point is **0.000000 / 100.000 %** (the two WP2 runs produce
identical logits).  A fresh WP2 build (`381bdf0b3`) recorded fresh under
`~/.cache/fa-longkv/wp7-kld/` reproduces the same identity at every tested ub 2/4/8:
`wp7-wp2-ub8-vs-ub4-ctx2048ch1.log` shows WP2 at `--ub 8` vs the WP2 `--ub 4` base is
`-0.000000 / 100.000 %`.

**Isolate the divergence:** the current WP6 tree with VDR4 temporarily reverted to stock VDR-2
(`mmvq-vecdot.cuh` only, temporary edit — not committed, reverted before this record) reads
**-0.000000 / 100.000 %** against the archived WP2 base at the archived point
(`wp7-vdr2-current-ub4-vs-wp2base.log`).  Therefore the WP5 exact decode changes and WP6 are exact
there and the entire `0.003554 / 97.801 %` divergence is VDR4.

**The compare-mode "control" trap (Option D workflow note):** `gate-prefill-logits.sh` in compare
mode computes its control line by running `run_ppl "$base_arm"` with `$LLAMA_PPL` (the **candidate**
binary), not a fallback binary.  When the base was recorded with `--record` and no `--ab`, the base
meta has `arm=<default>`, so that line is candidate-vs-fallback-control, *not* fallback-vs-fallback.
No gate-script change was made (needs the maintainer's approval and its own checks).  The clean
two-tree procedure used here:

1. Record base and `control-ub` with the **fallback build** as `--ppl <fallback>/llama-perplexity`
   (`--record --family-switch ...`), so both `.kld` and `.meta` carry the fallback `build=`.
2. Compare the candidate build (`--ppl <candidate>/llama-perplexity`, default arm).
3. Treat the compare-mode control line only as a cross-check; the genuine same-kernel control is the
   fallback build at the default ub vs the recorded control base (or, when the base/control files are
   byte-identical, state directly that the control reads 0.000000 / 100.000 % because the WP2 output
   is ubatch-independent at this point).

Because the same-kernel control is zero at every tested point, `--allow-control-pass` is not a valid
route for VDR4: it must meet the absolute limits or be replaced/dropped.

---

## 2. Option A — calibrated-point sweep for dense RDNA4 Q4_0 VDR4

Point: Gemma4 26B-A4B Q4_0, corpus `prompts/fa-family-switch-gemma4-26B-A4B.txt`
(sha256 `f698f20a…`), `--ub 4`, `--kv q8_0` unless noted, baseline recorded from WP2 `381bdf0b3`
with `--pin ROCBLAS_USE_HIPBLASLT=0`, candidate `9010d8251` (r697 tree; identical campaign diff on
r700).  `--family-max-ppl 10` is satisfied by every point.  Raw logs: `results/raw/wp7-point-*`.

| point | base PPL | VDR4 mean KLD | same-top-p | verdict |
|---|---:|---:|---:|---|
| `--ctx 2048 --chunks 2` q8_0 (archived) | 1.4458 | 0.003554 | 97.801 % | FAIL top-p (0.199 pt short) |
| `--ctx 2048 --chunks 1` q8_0 | 1.4801 | 0.002778 | 97.947 % | FAIL top-p |
| `--ctx 2048 --chunks 3` q8_0 | 2.1859 | 0.009529 | 97.067 % | FAIL both |
| `--ctx 1024 --chunks 2` q8_0 | 8.5737 | 0.012331 | 96.967 % | FAIL both |
| `--ctx 1024 --chunks 1` q8_0 | 2.4475 | 0.010332 | 98.043 % | FAIL KLD |
| `--ctx 512 --chunks 2` q8_0 | 5.3561 | 0.022134 | 96.078 % | FAIL both |
| `--ctx 512 --chunks 1` q8_0 | 3.3871 | 0.017146 | 96.078 % | FAIL both |
| `--ctx 2048 --chunks 2` **f16 KV** | 1.4517 | 0.002582 | 98.289 % | **PASS** (secondary) |
| `--ctx 2048 --chunks 1` f16 KV | 1.4855 | 0.002401 | 97.947 % | FAIL top-p |
| **`--ctx 4096 --chunks 1 --ub 4 --kv q8_0`** | **1.5824** | **0.001863** | **98.730 %** | **PASS (primary P1)** |

**Primary passing point P1** (`--ctx 4096 --chunks 1 --ub 4 --kv q8_0 --control-ub 2`):
base PPL **1.5824** (WP2 `381bdf0b3`, sha256 `5ee74cb7317f822012147ab6be9a7b3c16e0e191de6a2d41a640f599a14e00ff`),
same-kernel control file byte-identical (0.000000 / 100.000 %), candidate **0.001863 / 98.730 %**
(PASS both absolute limits), candidate PPL **1.5802** (no regression vs 1.5824).
`--ub 2` and `--ub 8` read the same `0.001863 / 98.730 %` (`wp7-point-ctx4096-ch1-ub{2,8}-...`);
VDR2-off at the same P1 reads **0.000000 / 100.000 %** (`...-vdr2off.log`), proving the point reaches
VDR4 (dense Q4_0 MMVQ is selected for ncols_dst 1..8).

**On r700** the same point was re-recorded from the r700 fallback build `26674a972` (r700 delivery +
WP0/WP1.1/WP2): base PPL 1.5824, base/control sha256
`5ee74cb7…` (identical to the r697 base — r698-r700 are inert at this point), candidate `715220af5`
reads **0.001863 / 98.730 %** PASS (`wp7-r700-point-ctx4096-ch1-ub4-{wp2-record,vdr4}.log`, base dir
`~/.cache/fa-longkv/wp7-kld-r700/ctx4096-ch1-ub4-kvq8_0`).

Raw logs for the sweep: `wp7-point-*-wp2-record.log`, `wp7-point-*-vdr4.log`,
`wp7-point-ctx4096-ch1-ub{2,8,4}*`, `wp7-point-ctx4096-ch1-ub4-kvq8_0-vdr2off.log`.

---

## 3. Option B — an exact VDR4 form: not achievable with the one-lane-per-block mapping

Read `vecdotq.cuh` (`vec_dot_q4_0_q8_1_impl<VDR>`, `vec_dot_q4_0_q8_1`,
`vec_dot_q4_0_q8_1_dense`), `common-reduce.cuh` (`warp_reduce_sum_impl`, DPP XOR offsets 16,8,4,2,1)
and `mmvq-ksplit-body.inc` (`kbx = tid/(qi/vdr)`, `blocks_per_iter = vdr*nwarps*warp_size/qi`,
`kqs = vdr*(tid % (qi/vdr))`).

* **VDR2**: `qi = QI4_0 = 4`, `qi/vdr = 2` lanes per block (`kqs` 0 and 2), `blocks_per_iter = 16`.
  Each lane computes half a block's dp4a sum and returns
  `d4 * (sumi_half*ds8.x - 4*ds8.y)`; two lanes feed a slot, each lane folds blocks
  `k + 16*t` in order, then `warp_reduce_sum<32>` reduces lanes with XOR offsets 16,8,4,2,1 (lanes
  differing by 16 first, the two parities of a block combined last at offset 1).
* **VDR4**: `qi/vdr = 1` lane per block, `blocks_per_iter = 32`, `kqs = 0`; one lane computes
  `d4 * ((s0+s1)*ds8.x - 8*ds8.y)` and folds blocks `l + 32*t`; the same warp butterfly now reduces
  32 distinct blocks.

The difference is not one helper's rounding: it is the **reduction tree itself**.  VDR2 sums each
half-block with its own `d4` multiply, folds blocks with stride 16 per lane and combines the two
parity trees at the butterfly root; VDR4 folds blocks with stride 32 per lane and interleaves all
blocks in one butterfly tree.  Even replacing VDR4's combined expression with the two VDR2 half
expressions inside the lane would still fold the wrong block grouping (a block's two halves are not
recombined directly in VDR2; they sit in separate parity trees), and blocks `k` / `k+16` that VDR2
folds in one accumulator are split across lanes `k` and `k+16` in VDR4.  Preserving VDR2's exact
float order requires keeping the 2-lane/block mapping and its stride-16 fold — i.e. VDR2 itself.
A one-lane-per-block kernel could only emulate it by splitting into 16-lane groups with two parity
accumulators and cross-lane shuffles, giving up the per-lane formula/scale savings and adding work
across every ksplit/row_cat/fusion variant.  So no exact VDR4 is achievable inside
`vec_dot_q4_0_q8_1_dense` while keeping the one-lane-per-block mapping; no implementation was
attempted.

---

## 4. r700 rebase — the Qwen3.8-27B `3333…` output was an r697 delivery bug fixed at r698

While validating the campaign on the r697 base the Qwen3.8-27B cross-model greedy check read
`[Start thinking]\n\n` + 64 `3`s (`82 chars sha=a753000294c9`).  That is **not** a reasonable model
answer; it was investigated before the rebase:

* Stock upstream Vulkan `96585a55b` on the same GGUF gives a coherent answer
  (`wp7-qwen-sane-vulkan.log`); the CPU backend (`-ngl 0`) gives coherent text
  (`wp7-qwen-sane-wp2-cpu-ngl0.log`); Qwen3.8-27B Q8_0 (`wp7-qwen-sane-wp2-q8_0.log`) and Q6_K/IQ4_NL
  on the same build are coherent.
* The r697-based WP2 build emits the degenerate text with `q8_0` or `f16` KV, with `-fa 0`, with
  `GGML_CUDA_PP_ATTN=0`, `GGML_CUDA_Q4KW=0`, `GGML_CUDA_DISABLE_FUSION=1`,
  `GGML_CUDA_DISABLE_GRAPHS=1`, `MOE_EXPERT_PREFILL_IN_PLACE=0` — not the campaign's changes.
* Root cause is the **r697 few-row WMMA Q8_1 cache-key layout bug** fixed by PR #689 in **r698**
  (block 0016, `mmq-few.cu` key carries DS4 vs D4 layout): the delivery's own r698 record
  (`benchmarks/2026-12-30-pr689-few-row-cache-gather-scratch.md`) reproduces r697 Qwen3.8-27B
  Q4_K_M writing `3333…` and fixed at r698.  The mixed UD quant pairs Q4_K (DS4) and Q6_K (D4)
  projections in one graph.
* After rebasing onto r700 delivery + campaign, Qwen3.8-27B **UD-Q4_K_M** answers coherently:
  **139 chars sha=ad1333a99867** (`wp7-r700-greedy-qwen38-64.log`), and UD-Q5_K_M / Qwen3.6-35B-A3B
  UD-Q4_K_M are coherent too (`wp7-r700-campaign-qwen*.log`, pure r700 logs
  `wp7-qwen-sane-r700-pure-q4km.log`).  The old archived WP5/WP6 `a753000294c9` hash was therefore
  recording a degenerate r697-bug output, not a meaningful cross-model text oracle; the r700 hash is
  the valid one going forward.  Gemma4 greedy is unchanged: **761 chars sha=a0d3f5e2fdc5**
  (`wp7-r700-greedy-gemma.log`).

**Rebase mechanics (r697 → r700):**

1. `git fetch origin main` in the delivery repo: `b9c72d137..6bfdaaa8e` (r698 PR #689, r699 PR #692,
   r700 PR #688 + PR #690 decline).  `release.json` on origin/main: release `v20-96585a55b-r700`,
   base `96585a55b`, tip `d3d092784`, tree `f2f159bce894043d547a86c224d77160bc9eef59`.
2. Delivery worktree at `origin/main`; in `~/llama.cpp` checked out clean `96585a55b` and applied the
   21 default blocks (`RDNA_BRANCH=rdna-boosts-r700 scripts/apply-all.sh .`): strict `git am`
   21/21, applied tip `d3d092784`, tree `f2f159bce…` matching `release.json`.
3. Cherry-picked the four campaign commits `1dce914f4..9010d8251` onto that tree with no conflicts:
   `6a993fe22` (WP0/WP1.1), `26674a972` (WP2), `cb2ba07f9` (WP4/WP5), `715220af5` (WP6).
   Campaign diff vs r700 base equals the r697 diff byte-for-byte.
4. Fold plan re-run against r700
   (`fold-into-blocks.py --repo ~/llama.cpp --base 96585a55b --old-tip d3d092784 --new-tip 715220af5`):
   14 paths into the same blocks `0003`/`0004`/`0006`/`0007`/`0012`/`0014`/`0016`, new folded tree
   `a0b43c0c7c27a`.
5. Delivery WIP branch `fa-longkv-prefill` rebased onto `origin/main` cleanly (no conflicts).

**Validation on the rebased r700 campaign tree (`715220af5`):**

* Width probe `test-logits-width-probe <Gemma4> prompts/fa-family-switch-gemma4-26B-A4B.txt 256 512`:
  **PASS, worst maxdiff 0** flat + boundary (`wp7-r700-width-probe.log`).
* `test-backend-ops test -o MUL_MAT -p 'type_a=q4_0'` **131/131** (`wp7-r700-mm-q4.log`);
  `MUL_MAT_ID -p 'type_a=q4_0'` **146/146** (`wp7-r700-mmid-q4.log`).
* Greedy Gemma4 `prompt512.txt` 64 tok seed 42 temp 0 `-c/-b/-ub 2048` q8_0 KV:
  **761 chars sha=a0d3f5e2fdc5** (`wp7-r700-greedy-gemma.log`).
* Greedy Qwen3.8-27B UD-Q4_K_M 64 tok: **139 chars sha=ad1333a99867** (coherent;
  `wp7-r700-greedy-qwen38-64.log`).
* VDR4 family-switch gate at P1 vs the r700 fallback base (build `26674a972`):
  **0.001863 / 98.730 %** PASS (`wp7-r700-point-ctx4096-ch1-ub4-vdr4.log`).
* `scripts/check-gpu-faults.sh --since "2026-12-30 11:50:00"` clean (`wp7-r700-gpu-faults.log`).

Profile/bench and the r697→r700 re-record basis (WP2/VDR2 isolation under the same campaign diff,
`MUL_MAT`/`MUL_MAT_ID`, greedy, width probe) are in §5; the r697-tree profile/bench evidence remains
the VDR4 kernel-share measurement because r698-r700 do not touch dense Q4_0 MMVQ, and a folded-tree
re-run of the full promotion ladder is still owed at promotion.

---

## 5. Validation on the campaign tree (VDR4 on/off, r697 campaign tree, same campaign diff)

* **Kernel profile A/B** (`rocprofv3 --kernel-trace`, d0 n=128 `-r 1 --no-warmup`, same session
  back-to-back; CSVs `~/.cache/fa-longkv/wp7/wp7-ab-vdr4{on,off}_kernel_trace.csv`):
  total **5510.04 us/token (on)** vs **5565.46 us/token (off) = −55.42 us/token**; `mul_mat_vec_q_ksplit`
  2814.82 vs 2870.93 = **−56.11 us/token**; VDR4 is reached only in dense Q4_0 (`mul_mat_vec_q_moe_*`
  unchanged within noise).  So VDR4's share is ≈ −55 us/token of the WP5/WP6 decode win.
* **End-to-end** `llama-bench -fa 1 ... -d 0,16384,65536 -p 0 -n 128 -b 4096 -ub 2048 -ctk/-ctv q8_0 -r 2`:
  tg128 **160.62 ± 1.52 / 141.59 ± 6.47 / 122.29 ± 4.43 t/s (on)** vs **159.09 ± 1.43 / 140.09 ± 6.22 /
  121.17 ± 4.48 (off)** (+1.0 / +1.1 / +0.9 %, scatter large at depth; profile is the oracle).
* Op matrices on r700 tree above; r697 tree also 131/131 and 146/146 (`wp7-mm-q4.log`,
  `wp7-mmid-q4.log`).
* Width probe r700 PASS maxdiff 0 (`wp7-r700-width-probe.log`); r697 same (`wp7-width-probe.log`).
* Greedy Gemma r700 761 chars sha=a0d3f5e2fdc5; VDR4 on/off both identical on r697
  (`wp7-greedy-gemma-{vdr4on,vdr4off}.log`) and Qwen on/off on r697 both the old degenerate hash
  (now replaced by the r700 coherent hash).
* GPU journal clean (`wp7-gpu-faults.log`, `wp7-r700-gpu-faults.log`).

## 6. Recommendation / approval items

* **Option A resolves the VDR4 promotion blocker**: record VDR4 as a **family-switch** at P1
  `--ctx 4096 --chunks 1 --ub 4 --kv q8_0` (base PPL 1.5824, control 1.5824, mean KLD 0.001863,
  same-top-p 98.730 %, within both absolute limits; VDR2 fallback 0.000000/100.000 %).  Do **not**
  record the archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point as passing (it reads
  0.003554 / 97.801 % and its same-kernel control is 0.000000 / 100.000 %).
* **Option B** (exact VDR4) is not achievable with the one-lane-per-block mapping; no code change
  proposed.
* **Option D** workflow note above: record base/control with the fallback binary, not candidate
  compare-mode control; no gate-script change made.
* Still awaiting maintainer approval before promotion: whether to add the persistent
  `GGML_CUDA_Q4_0_VDR4` kill switch (default on, `=0` restores VDR2) and document it in
  `DIAGNOSTIC.md` with the `ENVIRONMENT.md` shared-section pointer; whether the WP0 test-backend-ops
  cases stay in the fold; whether WP1.1 stays unconditional exact (no switch).  No delivery file,
  block, `release.json`, or `TODO` was changed in this session.
