# WP6 — dense shared FFN GEGLU→down Q8_1 (exact) + VDR4 KLD re-check (2026-12-30)

WIP only: nothing in delivery `patches/`, `release.json`, blocks or `TODO.md`.  No new env
var/option/block/TODO.  Fork branch `~/llama.cpp:fa-longkv-exp` tip **`9010d8251`** (base r697
`1dce914f4`; previous `9c6625384` = WP4/WP5); `build-rocm` built from the 9010d8251 working tree
(build-info string still says `9c6625384` because it was built just before the WIP commit).
Snapshots: `patches/wp6-dense-glu-q8.patch` (sha256
`e8ee4144de1632e14e4bd60b650faa09d7a5fb92669627b2329b5fd5ad00ff12`) and
`patches/fa-longkv-exp-2026-12-30-wp6.patch` (sha256
`a076655c9843155397c6f3a151f2835dfc82323646e0ff5b1fe97f0790452e1c`).

Model `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`; box `radix`, 1x R9700 /
gfx1201, ROCm 10.2, idle, sequential.  Pins `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`.

## 1. Decode-candidate assessment before promotion prep

| candidate from `wp5-decode-wins.md` §Next | measured cost | assessment |
|---|---:|---|
| **dense shared FFN GEGLU → down Q8_1** | 30 launches/token, 35.1 us/token (`quantize_q8_1`) | **taken** (exact, uses existing `GGML_CUDA_FUSE_GLU_Q8_1` switch); net **≈ −11.4 us/token** after the pair-kernel atomic/reread epilogue (see §2/§3) |
| attention decode combine | 30 launches/token, ~64 us | not taken: `parallel_blocks > 1` is what fills the 64-CU card even at d0 (SWA and global layers); removing the combine means changing the split-K policy or the tile kernel's final reduction (a reduction-order/scheduling change with a real risk of losing tile throughput), no small exact path found |
| router `topk_moe` | 30 launches/token, 163.6 us | not taken: folded router MUL_MAT+topk is latency/throughput bound at 128 expert blocks × 256 threads; a wider block / split-K needs an op/census oracle and likely a family-switch KLD record, plus a new tuning knob |
| norm single-block chains (`rms_norm3`/`hub`/`mul_rope`/`rms_norm_f32`) | ~610 us | not taken: single-block latency bound (~5.9 us/layer); splitting/altering occupancy changes the reduction order (family switch) across 30 layers and is broad |
| dense Q4_0 bandwidth residual | qkv 723 / out 448 / gate+up 425 / down 231 us | not taken: WP5 already measured and rejected rpb 1/4/8 and NT loads; further tiling is family-switch territory and VDR4 itself needs the numeric decision in §4 |

## 2. What changed (WP6 — dense gate/up+GEGLU publishes the down's Q8_1, exact)

Files (4, all existing delivery files):

| file | change |
|---|---|
| `ggml/src/ggml-cuda/mmvq-ksplit-body.inc` | in `has_fusion && ncols_dst == 1` dense kernels, after the GLU store: each block adds its valid rows to a per-32-row-group counter (`fusion.glu_q8_cnt`, lane 0), the completing block quantizes the group with one warp exactly as `quantize_q8_1` (same `amax/127`, `roundf`, `d * sum`, `half2` ds) and zeroes the row's padding blocks; guarded on `!ids`, `use_gate`, `!use_dst_gate`, `fusion.glu_q8 != nullptr`, `channel_dst == 0`, `sample_dst == 0`, `dst_type_eff == F32`, `QK8_1 % rows_per_cuda_block == 0` |
| `ggml/src/ggml-cuda/mmvq.cu` | arm the dense publish in `ggml_cuda_mul_mat_vec_q` when the fused gate+up+GLU call has `!ids && fusion->gate && !fusion->dst_gate && !fusion->shared_up`, `dst` is contiguous F32 `[nrows,1]`, `nrows % QK8_1 == 0`, and `ctx.glu_q8_1_node == dst`; allocates the cache entry keyed on the down's `src1` root (same key the down lookup uses); `ggml_cuda_glu_q8_1_mark` gains an `allow_decode` flag that permits `a->ne[1] == 1` for a dense `MUL_MAT` (default false, existing call sites unchanged) |
| `ggml/src/ggml-cuda/mmvq.cuh` | declaration default argument `allow_decode = false` |
| `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` | dense gate+up+GLU pair call sites (biased `i+4`, no-bias `i+2`) call `ggml_cuda_glu_q8_1_mark(..., allow_decode=true)` before `ggml_cuda_mul_mat_vec_q` and clear the marker after; gated by the existing `GGML_CUDA_FUSE_GLU_Q8_1=0` kill switch |

No new env var, option, block or TODO.  `GGML_CUDA_FUSE_GLU_Q8_1=0` is the kill switch (it disables the
standalone GLU→Q8_1 mark as well as the dense fused-pair mark; on Gemma4 that turns off both the
MoE standalone GEGLU Q8_1 publish and this dense publish).  The counter array is the existing
`ctx.moe_glu_q8_counters()` (lane 0, self-resetting per group; 66 groups ≤ 4096 on Gemma4).

## 3. Measurement

### Kernel profile A/B (same build, sequential back-to-back, `-r 1 --no-warmup`)

```bash
for arm in off on; do
  E=$([ $arm = off ] && echo GGML_CUDA_FUSE_GLU_Q8_1=0 || echo GGML_CUDA_FUSE_GLU_Q8_1=1)
  HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 env $E \
    rocprofv3 --kernel-trace --output-format=csv -o wp6-ab-$arm -d ~/.cache/fa-longkv/wp6 -- \
    ./build-rocm/bin/llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
      -d 0 -p 0 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1 --no-warmup
done
```

Raw CSVs: `~/.cache/fa-longkv/wp6/wp6-ab-{off,on}_kernel_trace.csv` (WP5 baseline:
`~/.cache/fa-longkv/wp4/wp5-decode128-final_kernel_trace.csv`, 5512.83 us/token).

| kernel (per token) | off | on | delta |
|---|---:|---:|---:|
| `quantize_q8_1<float>` | 60 launches, **65.98 us** | **0**, 0.00 us | −65.98 |
| `unary_gated_op_kernel<op_gelu>` (standalone MoE GEGLU) | 30, 42.45 us | 0, 0.00 us | −42.45 |
| `unary_gated_q8_1_op_kernel<op_gelu>` (standalone MoE GEGLU + Q8_1) | 0, 0.00 us | 30, 46.86 us | +46.86 |
| dense pair `mul_mat_vec_q_ksplit<Q4_0,1,true,rpb=2>` | 30, 426.35 us | 30, **447.97 us** | **+21.62** |
| all kernels total | 5542.43 us/token | **5507.96 us/token** | −34.47 |
| launches/token | 551.95 | **491.95** | −60 (30 unused cap-cache + 30 dense quantize removed; 30 unary swapped) |

Decompose the off→on delta into the two independent Q8_1 publishes (the off switch also reverts
WP5's MoE GLU→Q8_1):
* **dense publish (this WP6 change):** dense `quantize_q8_1` −32.99 us (30 launches at 1.10 us)
  + pair-kernel epilogue +21.62 us = **−11.37 us/token** net, 30 fewer launches.
* **MoE publish (already WP5):** `quantize_q8_1` −32.99 + (`unary_gated_q8_1` 46.86 −
  `unary_gated_op` 42.45) = −28.58 us/token.
* Sum −39.95 us vs measured −34.47 us (run-to-run ~5 us); a single mid-session `wp6-decode128`
  run also showed the GPU clock drifting ~+6 % uniformly across every kernel (total 5864.95
  us/token), which is why only the back-to-back off/on pair is quoted for the delta.

### End-to-end (Gemma4, d0, `-r 2`)

```bash
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0 -p 0 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 2
```

Default **160.49 ± 1.46 t/s**, `GGML_CUDA_FUSE_GLU_Q8_1=0` **157.49 ± 1.45 t/s** (off disables both
MoE and dense GLU→Q8_1; WP5 standing was 159.20 t/s).  The dense change alone is ~0.2 %, inside
`-r 2` scatter; the profile is the oracle for the delta.  Raw:
`results/raw/wp6-gemma-tg128-d0-{default,off}.log`.

### Validation

* **Exact KLD at token 1 (the reaching width):**
  `scripts/gate-prefill-logits.sh --record --ab "GGML_CUDA_FUSE_GLU_Q8_1=0" --base-dir
  ~/.cache/fa-longkv/wp6-kld --model <Gemma4> --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt
  --ctx 512 --ub 1 --kv q8_0 --pin "ROCBLAS_USE_HIPBLASLT=0"` (chunks auto-scaled 40→4 by the gate
  cost guard) reads base PPL 17.6185 and candidate **mean KLD −0.000000, same-top-p 100.000 %** —
  PASS (`results/raw/wp6-kld-ub1-denseglu-ab.log`, base at `~/.cache/fa-longkv/wp6-kld/`).
  Both arms' Q8_1 arithmetic is `quantize_q8_1`'s; `GGML_CUDA_FUSE_GLU_Q8_1=0` reverts both the
  MoE standalone mark and this dense publish, so this is a clean exact-fallback A/B.
* **Greedy text:** `prompt512.txt`, 64 tokens, seed 42, temp 0, `-c/-b/-ub 2048`, q8_0 KV:
  default **761 chars sha=a0d3f5e2fdc5** == `=0` **761 chars sha=a0d3f5e2fdc5** == WP2/WP5
  (`results/raw/wp6-greedy-gemma-{default,off}.log`).
* **Width probe:** `test-logits-width-probe <Gemma4> prompts/fa-family-switch-gemma4-26B-A4B.txt
  256 512` → `width_purity=PASS (worst maxdiff 0)` flat and boundary
  (`results/raw/wp6-width-probe.log`).
* **Canonical WP2 family-switch point re-checked on the current tree:**
  `--family-switch --allow-control-pass --base-dir ~/.cache/rdna-boosts/gates/fa-longkv --model
  <Gemma4> --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 2048 --chunks 3 --kv q8_0
  --pin ROCBLAS_USE_HIPBLASLT=0`: candidate **0.007057 / 98.110 %** vs same-kernel control
  **0.012379 / 97.198 %** (base PPL 2.1436) — unchanged from WP2 (`results/raw/wp6-kld-canonical-ch3-current.log`).
* **Cross-model Qwen3.8-27B UD-Q4_K_M:** greedy default == `GGML_CUDA_FUSE_GLU_Q8_1=0`
  (**82 chars sha=a753000294c9** both, `results/raw/wp6-qwen-greedy-{default,off}.log`).  Bench
  (`-fa 1 -d 0,16384 -p 512 -n 128 -b 4096 -ub 2048 -ctk/ctv q8_0 -r 2`): pp512 d0 **1702.85**,
  tg128 d0 **33.98**, pp512 d16384 **1508.88**, tg128 d16384 **32.26**
  (`results/raw/wp6-qwen-bench.log`) — within noise of the WP5 record
  (1688.44 / 33.93 / 1511.75 / 32.23).
* **GPU journal:** `scripts/check-gpu-faults.sh --since "2026-12-30 10:40:00"` clean
  (`results/raw/wp6-gpu-faults.log`).
* **Op matrices:** the existing delivered op matrix was not rerun this session; the Q8_1 output is
  checked by the exact ub1 KLD + greedy + width probe.  `MUL_MAT` Q4_0 131/131 and `MUL_MAT_ID`
  Q4_0 146/146 are from WP5 on the same kernels and remain owed on a promotion build.

## 4. FINDING — the WP5 VDR4 KLD record is not reproducible; the archive's "control" was not a same-kernel control

This is a **promotion blocker for the dense Q4_0 VDR4 family switch** (`vecdotq.cuh` /
`mmvq-vecdot.cuh`, WP5 §5), reported before any delivery change.

1. **Clean WP5 build vs the archived WP2 base.**  Stashed the WP6 changes, rebuilt the clean
   9c6625384 tree, and ran the exact archived decode-width point (`--family-switch
   --allow-control-pass --base-dir ~/.cache/fa-longkv/wp4-kld --model <Gemma4> --corpus
   prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 2048 --chunks 2 --ub 4 --control-ub 2 --kv
   q8_0 --pin ROCBLAS_USE_HIPBLASLT=0`).  Candidate reads **mean KLD 0.003554 / same-top-p 97.801 %**
   — *not* the `-0.000000 / 100.000 %` in `wp5-decode-wins.md` (§ `results/raw/wp6-kld-wp5clean-ub4.log`).
   The identical build at `--ub 2` vs the same ub4 base also reads **0.003554 / 97.801 %**
   (`results/raw/wp6-kld-wp5clean-ub2-vs-ub4base.log`), so the divergence is not ubatch noise.
2. **The two archived base files are byte-identical.**  `wp4-kld/...-ub4-ch2...kld` and its
   `...-control-ub2.kld` both have sha256 `2f65124cf46d40bfca700c2181615ba20df6879748dc8274794b26a8676f31f1`
   (the metas record the same `base_sha256`).  So the WP2 build's ub4 and ub2 logits are identical
   at this point; the *correct* same-kernel reordering control (fallback ub2 vs fallback ub4) is
   **0.000000 / 100.000 %**, not 0.003554.
3. **Why the archived log showed a control of 0.003554.**  `gate-prefill-logits.sh` in compare
   mode runs the control arm with `base_arm` from the base meta.  The WP5 ub4 base was recorded
   with `--record` and no `--ab`, so `arm=<default>` and the compare-mode "control" run uses the
   **candidate** binary at the candidate's `--ub 4` against the ub2 control base — that is
   candidate-vs-WP2-ub2 = candidate-vs-WP2-ub4 = 0.003554 here, not a same-kernel control.  The
   archived `wp4-kld-candidate-ub4.log` also records `candidate: build=381bdf0b3` (the WP5 dirty
   build log `build-candidate-final.log` shows `ggml commit: 381bdf0b3-dirty`), and its
   `-0.000000` line is inconsistent with the byte-identical base/control files on disk.
4. **Consequence under the numeric policy.**  VDR4 at the decode-width ub4/ub2 point is
   **0.003554 / 97.801 %** against a **0.000000 / 100.000 %** control: it misses the absolute
   top-p floor (98.0 %) by 0.199 points and is worse than the same-kernel control on both metrics,
   so `--allow-control-pass` cannot carry it.  Under `AGENTS.md` ("numeric exception") a default-on
   mechanism that falls below 98.0 % same-top-p requires an explicit maintainer exception (or a
   different calibrated point with a valid non-zero same-kernel control, or dropping VDR4).
   **No delivery change should fold VDR4 until the maintainer decides.**  VDR4 also has **no kill
   switch today** (`#if defined(RDNA4)` in `mmvq-vecdot.cuh`); adding one needs approval (§
   `PROMOTION-PROPOSAL.md`).
5. **Also note for promotion:** the WP2 `fattn-prefill-rdna4.cu` constants have stale comments
   (`PP2_GROUPS = 4; // 5 row groups x 2 ... = 10 warps`, `PP2_BQ = PP2_ROWS / PP2_GQA; // 10 query
   tokens per block`) while the final geometry is 4 groups / 8 warps / BQ 8 tokens; fix the comments
   (and the `PP2_BQ=8` static assert already holds) in the promotion fold.  And
   `DIAGNOSTIC.md`'s `GGML_CUDA_MOE_ROWS_ABREAST` row still says "RDNA2 only" although r697 enabled
   it on RDNA4 (`RDNA2 || RDNA4`); WP5's lean kernel selection requires `moe_rows_abreast` on
   RDNA4, so the docs row should be corrected in the promotion docs pass.

## Raw files

`results/raw/wp6-*` (epilog, greedies, width probe, KLD logs, Qwen bench/greedy, Gemma tg
A/B, gpu faults); kernel-trace CSVs under `~/.cache/fa-longkv/wp6/`.

## WP7 amendment (2026-12-30) — VDR4 blocker resolved; r700 rebase

* **VDR4 is a family-switch PASS at a calibrated point, not an exception:** the in-domain sweep in
  `results/wp7-vdr4-calibration-and-r700-rebase.md` §2 found P1 `--ctx 4096 --chunks 1 --ub 4 --kv
  q8_0`: base PPL 1.5824, true same-kernel control 0.000000 / 100.000 % (base/control files
  byte-identical), candidate **0.001863 / 98.730 %** PASS (candidate PPL 1.5802); VDR2-off at the
  same point reads 0.000000 / 100.000 %, isolating VDR4 and proving the point reaches it.  The
  archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point remains **0.003554 / 97.801 % FAIL** and
  must not be recorded.  Secondary passing point: `--ctx 2048 --chunks 2 --ub 4 --kv f16`
  0.002582 / 98.289 %.
* **Exact VDR4 is not achievable** with the one-lane-per-block mapping: the mapping itself defines
  the VDR2 reduction tree (2 lanes/block, stride-16 fold, parity trees at the butterfly root) — see
  WP7 §3.
* **Compare-mode control trap:** `gate-prefill-logits.sh` runs its control comparison with the
  candidate `$LLAMA_PPL` and the base meta's `base_arm`; when the base was recorded without `--ab`
  (`arm=<default>`) that line is not a same-kernel control.  Record base and control with the
  fallback binary as `--ppl` (two-tree procedure), no gate change made.
* **The cross-model Qwen3.8-27B greedy hash `a753000294c9` (`…3333…`) in §3 was an r697 delivery
  bug**, not a meaningful text oracle: the r697 few-row WMMA Q8_1 cache-key layout bug (mixed Q4_K
  DS4 / Q6_K D4) fixed by PR #689/r698.  After rebasing the campaign onto delivery r700
  (`d3d092784` + campaign commits → `715220af5`), Qwen3.8-27B UD-Q4_K_M greedy is coherent
  **139 chars sha=ad1333a99867**, Gemma4 greedy unchanged **761 chars sha=a0d3f5e2fdc5**; the r700
  point re-recorded from fallback `26674a972` reads 0.001863 / 98.730 %.
