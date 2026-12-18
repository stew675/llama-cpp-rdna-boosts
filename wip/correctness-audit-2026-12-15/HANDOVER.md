# Correctness-audit campaign handover (next session)

**State after r558 (2026-12-18, tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`,
A7 resolved in the working chain; tag/push pending sign-off):**
A4 (r555), A7 (r558) and A8 (r556, with Option B exact gfx11 dense landing at r557) resolved; A1-A3, A5-A6 and the
policy/record work remain open.  `README.md` carries the per-item status table and the active list;
`AUDIT.md` and `AUDIT-r542.md` are dated snapshots (do not rewrite them); `RESOLUTION-A4.md` and
`RESOLUTION-A8.md` are the templates for a resolved item; `TODO.md` #474 is the open handle.  The A8/A8-Option-B
records are `archive/work/rdna3-mmb-bf16-precision/` and `archive/work/rdna3-mmb-exact-dense/`.

**Selected next item: A7 `GGML_CUDA_MMB_ROUTED`.**  Current status in `AUDIT-r542.md` §3: routed MMB is off on
RDNA3_0/RDNA4 and on elsewhere (gfx1151).  The routed path is the BF16-WMMA dequantising tile (A8's arithmetic
family) and the IQ4_XS MoE point reads 0.007396 / 96.667 % (over 0.005 / 98.0 %; same-kernel control
0.010867 / 93.333 %), IQ4_NL 0.001836 / 99.216 %.  r557's gfx11 exact per-32 `Q8_1 x INT8-WMMA` dense work
(dense `Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S`, 16-byte gfx11 WMMA fragment, exact activation cache) is the pattern to
reuse for an exact routed path.

**Follow-up cleanup requested 2026-12-18 (after A7):** the old divergent BF16 routed MMB path
(`mmb_routed_kernel` / `mmb_routed_glu_kernel` and their dispatchers) is superseded by the r558 exact
routed path; drop it in a later block `0006` amendment without tombstones once r558 is released.

**Files to read first:** `AGENTS.md`, `TODO.md` #474, this campaign's `README.md`, `AUDIT-r542.md` (item details
and §5/§6), `AUDIT.md` §A7, `RESOLUTION-A4.md`, `RESOLUTION-A8.md`, the r555/r556/r557 benchmark records
(`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`,
`benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`,
`benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`), and `archive/work/rdna3-mmb-exact-dense/`.

**Environment:** this repo (`~/llama-cpp-rdna-boosts`) holds `patches/` and the records; `~/llama.cpp`
(`rdna-boosts` branch, build with `~/bin/build-llama-rocm`, ROCm 10.2) is where blocks are amended and rebuilt;
local models live under `/llm/models/` (including the Qwen4-35B-A3B BF16 baseline at
`/llm/models/Qwen4/35B-A3B/BF16/`).  Remote gfx11 boxes: `fingon` (gfx1100) and `halo` (gfx1151), each with
`~/llama-scratch` (`build-rocm`) and `~/gate529`; sync source with `rsync -a --no-times` (or touch changed
sources), never overwrite remote build dirs.  Always pin `HIP_VISIBLE_DEVICES=0` / `ROCBLAS_USE_HIPBLASLT=0` and
use `--lazy-mode off` for performance arms; never run benchmarks in parallel; never push from `~/llama.cpp` or
to upstream.

## Continuation prompt

```
Continue the correctness-divergence campaign in ~/llama-cpp-rdna-boosts/wip/correctness-audit-2026-12-15/
at the r557 checkpoint (tag v20-c4b6890f8-r557, tree 104b15260eec61035db9a9e8a329195457e3ed7d, derived tip
1ce209c0e; A4 resolved r555, A8 resolved r556 with Option B exact gfx11 dense at r557).

Selected item: A7 -- GGML_CUDA_MMB_ROUTED (conditional default: off on RDNA3_0/RDNA4, ON elsewhere/gfx1151).
Read first: AGENTS.md, TODO.md #474, wip/correctness-audit-2026-12-15/README.md,
wip/correctness-audit-2026-12-15/AUDIT-r542.md (§3 item A7, §5/§6), AUDIT.md §A7, RESOLUTION-A4.md,
RESOLUTION-A8.md, HANDOVER.md, benchmarks/2026-12-18-rdna3-mmb-exact-dense.md,
benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md,
benchmarks/2026-12-18-moe-kq-f16-default-revert.md, archive/work/rdna3-mmb-exact-dense/ (README + logs),
and archive/work/rdna3-mmb-bf16-precision/ (A8 history).  Current source in ~/llama.cpp (delivery tree):
ggml/src/ggml-cuda/mmb.cu (mmb_routed_flag, c.routed in mmb_arch_defaults, mmb_routed_kernel /
mmb_routed_glu_kernel / mmb_routed_kernel_dispatch / mmb_routed_glu_kernel_dispatch, MMB_GLU fused census,
mmb_routed_thresh/glu_thresh, the r557 gfx11 fragment shim and MMB_I8_* exact helpers),
ggml/src/ggml-cuda/mmq-moe-kq-f16.cu (the exact INT8-WMMA routed IQ/Q2_0 path and GGML_CUDA_MOE_KQ_I8_IQ;
check its arch scope on gfx11), and mmid.cu's ggml_cuda_launch_mm_ids_helper (dst skipped-slot zeroing).

Baseline A7 record: IQ4_XS 35B-A3B MoE point mean KLD 0.007396 / same-top-p 96.667 % (over the 0.005 / 98.0 %
limits; same-kernel -ub 256 control 0.010867 / 93.333 %), IQ4_NL 0.001836 / 99.216 % (text unchanged).  The
routed MMB path is the BF16-WMMA dequantising tile (same arithmetic family as A8) and is default ON only on
RDNA3_5/gfx1151 today; on RDNA3_0/routed is off because it was a prefill loss there (INVARIANTS r376).

Goal: resolve A7 with the same preference that resolved A8 at r557 -- an exact per-32 Q8_1 x
quantized-weight INT8-WMMA routed path for gfx11 (the types needed to close the measured points, e.g.
IQ4_XS/IQ4_NL and any others on the routed model), reusing the gfx11 16-byte WMMA fragment shim and the exact
per-32 activation quantizer/cache where valid, with the routed threshold/dispatch and fused gate+up+SwiGLU
lane kept chain-equivalent.  Default ON on gfx1151 only after the exact-fallback gate passes on the A7 point
(target within 0.005 / 98.0 %, ideally 0.000000 / 100.000 %) with census proving the new kernel fired, plus a
beneficial benchmark against both the r557 default and GGML_CUDA_MMB_ROUTED=0.  Types without an exact kernel
should stay on stock routed MMQ (or have the divergent BF16 routed path stand down) rather than stay a
divergent default.  Do not re-enable the divergent BF16 routed tile by default; if an exact path is not
feasible, fall back to documenting and reverting the default for the failing type/point.  Provide/keep a
consistent kill switch (reuse GGML_CUDA_MMB_ROUTED and existing per-feature knobs/census where possible),
preserve the routed skipped-slot (id=-1) contract fixed at r557, and check block closure before any cross-block
hunk.

Workflow: reproduce the A7 baseline first on the gfx11 boxes (find the exact IQ4_XS/IQ4_NL MoE model and point
used by the record -- check /llm/models/ and the named records; --lazy-mode off, HIP_VISIBLE_DEVICES=0,
ROCBLAS_USE_HIPBLASLT=0, never benchmarks in parallel, never push from ~/llama.cpp/upstream).  Then implement
the fix in the owning block (likely block 0006; check check-block-closure.py), amend the block chain in
~/llama.cpp, regenerate patches and release.json (next release revision r558), run validate-set.sh and the
whole-set all build.  Required validation: exact-fallback prefill-logit gate on gfx1151 (and gfx1100 if
affected) with non-vacuous census; test-backend-ops -o MUL_MAT_ID for every type added (including skip=1 and
the routed fusion/GLU path and the dispatch tile thresholds); same-seed greedy text default == exact fallback;
llama-bench --lazy-mode off comparing new default vs r557 default vs stock fallback on halo (and fingon if
relevant); on gfx1201 canonical gate-prefill-logits, gate-mmb-fp8, gate-mmb-i8, coherence,
check-shlib-symbols, check-gen-docs, check-gpu-faults; record gate evidence against the new tree.  Update
WORKLOG.md / INVARIANTS.md / DIAGNOSTIC.md / ENVIRONMENT.md / patches/README.md, add a benchmark record, mark
A7 RESOLVED in this campaign's README.md and update wip/CAMPAIGNS.md and TODO.md #474.  Post an issue #558
follow-up comment (no emdashes) covering what was found, what was fixed, results, and how to restore the old
path.  Before creating any new block or cutting a release/tag/push, stop and ask the maintainer for sign-off
unless already authorized.
```
