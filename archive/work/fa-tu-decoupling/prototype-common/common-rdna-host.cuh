// The delivery's NARROW `common.cuh` additions, split out of it for build time.
//
// WHY.  `common.cuh` is upstream's catch-all and 318 objects include it, so an edit to anything in it rebuilds
// the whole backend -- measured on the r508 tree, and ccache cannot help because the preprocessed stream
// changes.  These functions are called by 1-13 objects each, so they live here and only their call sites
// include the header: an edit to one of them now rebuilds ~13 objects instead of 318.
//
// THE RULE THIS FILE ENFORCES: **`common.cuh` must never include this header** (nor
// `common-rdna-dev.cuh`), or the 318-object cone is back.  A function that `common.cuh` itself calls therefore
// cannot move here -- see the exclusions in `wip/fa-tu-decoupling/tools/split-common.py`.
//
// This is S2 of `wip/fa-tu-decoupling/`; the census and its numbers are `MEASUREMENTS.md` M8.
#pragma once

#include "common.cuh"

// Read-once diagnostic flags.  These are queried on per-allocation / per-table paths and getenv() is
// expensive on Windows; a function-local static caches the answer for the process.
static inline bool ggml_cuda_work_alloc_debug() {
    static const bool on = getenv("GGML_CUDA_WORK_ALLOC_DEBUG") != nullptr;
    return on;
}

static inline bool ggml_cuda_cache_geom_debug() {
    static const bool on = getenv("GGML_CUDA_CACHE_GEOM_DEBUG") != nullptr;
    return on;
}

// RMS-norm reduction selector (issue #229) -- a NUMERICS switch, not a tuning knob.  The RMS sum's
// partial-sum grouping decides its last bits; every layer then differs by ~1 ulp and greedy MTP draft
// acceptance is a discrete function of that, so the grouping is part of the delivery's reference.
//
// Default: the strided scalar reduction upstream used before ggml-org/llama.cpp#29720.  Every recorded
// MTP/acceptance number, the adaptive-MTP controller's tuning and the decode-band norm fusions
// (`rms_norm_q8_1_f32`, gdn-conv's folded q/k norms, the GDN norm gate, `rms_norm_scale_pair_f32`) are
// built on it, and those kernels are documented bit-identical to `rms_norm_f32`, which only holds while
// both use the same grouping.
//
// `GGML_CUDA_RMS_NORM_VEC=1` opts into #29720's float4 grouping: a lane owns the four columns
// 4*i .. 4*i+3 of i = tid + k*block_size instead of one strided column per step.  Measured on gfx1201
// (Qwen3.8-27B UD-Q4_K_XL, 1 GPU): +1.0-2.7 % prefill, ~0 % plain decode, and a payload-dependent change
// in greedy text and MTP draft acceptance -- +0.7..+1.3 points of acceptance on the default arm (94k and
// 5k contexts), but 0.611 vs 0.792 acceptance (-18 % t/s) with the SSM decode fusions disabled (the
// shape issue #229 reports) and -7..-9 % tg on the reporter's own box.  With it on, the fused norm
// kernels above are *approximate* relative to the chain they replace (0.0005 mean KLD at `-ub 1`;
// measured exactly 0.000000 / 100.000 % on the default).  Every kernel documented as bit-identical to
// rms_norm_f32 consults this, so an arm stays coherent.
// GREEDY-PURITY.md §60, ENVIRONMENT.md, patches/README.md (block 08).
static inline bool ggml_cuda_rms_norm_vec() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_RMS_NORM_VEC");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// A view/no-op node between a producer and its consumer: it does not read differently, so a fusion
// window may step over it (the consumer still reads the same physical data).  Shared by the
// extracted fusion helpers (GDN/HC/SSM).
static inline bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// WORKAROUND for the gfx1201 grid-size dispatch stall (ROCm/legacy-rocm-build#6689, ROCm/TheRock#8634): a dispatch
// whose block count is a multiple of 256, or whose work-item count is a multiple of 65536, waits ~6-10 us before it
// runs (a 512-row BF16 GEMV: 17.8 us vs 8.8 us at 513 blocks).  A launch site that can take one extra block (the
// kernel returns at once for a block past its last row) asks this helper and adds that block; the arithmetic is
// unchanged.  Not the only workaround in the tree: mul_mat_vec_f_vb, hc_mix and the RDNA4 mmvq decode grid size
// their grids around the same stall.
// RDNA4 ONLY BY DEFAULT: the stall is measured on gfx1201, and on other HIP archs the extra block is a tail round of
// its own -- on gfx1100 a 196608-block single-warp mul_mat_vec_q_ksplit launch runs 18.6 us with the grid it asked for
// and 20.9 us with the padding block, and gemma-4-26B-A4B tg128 reads 0.6-1.0 % slower padded (2026-12-03, r413).
// So unset pads on RDNA4 only, GGML_CUDA_GRID_STALL_PAD=1 forces every HIP arch (the pre-r413 default) and =0 turns
// it off everywhere.  The arch test sits AFTER the shape test, so a launch that never pads pays nothing for it.
// BACKING IT OUT once AMD ships the fix: GGML_CUDA_GRID_STALL_PAD=0 turns it off at run time; to remove it, delete
// this function and its call sites (grep ggml_cuda_grid_stall_pad) -- the kernels' row guards are harmless left in.
//
// `site` names the launch in the GGML_CUDA_GRID_STALL_PAD_DEBUG line (`-lv 4`, or plain stderr), which is how a gate
// observes that a given site really padded instead of trusting it.  `pad_blocks` is how many blocks the caller's
// one-step pad ADDS: a grid whose x dimension is the row/tile count adds one block per extra y row, but a grid whose
// x dimension is a token count adds that many (issue #277, get_rows).  The pad is refused when it would land on
// another multiple of 256 -- launching an extra empty block row that cannot leave the condition is pure waste.
// The gfx1100 form of the dispatch stall (measured 2026-12-03 on the 7900 XTX, 96 CUs = 3072 wave32 slots at 16 waves
// per SIMD): a launch whose total wave count lies in the last 32 waves below one or two full loads of the GPU,
// [k*slots - 32, k*slots] for k = 1, 2, waits ~10 us before it runs (Q8_0 GEMV, K 2304: 384 rows 13.4 us, 386 rows
// 1.6 us; 3072 single-warp rows 12.8 us, 3074 rows 4.9 us; 3 and 4 full loads do not stall).  Padded past the band only
// for k = 1: there the padded launch wins at every K measured (384 rows 13.6 -> 3.2 us at K 2304, 14.8 -> 5.4 us at K
// 17408; 3072 rows equal or faster), while at k = 2 a long-K launch loses (6144 rows, K 8192: 24.8 -> 27.6 us; the
// Qwen3.8-27B 6144-row GEMV 30.0 -> 35.5 us).  Returns how many blocks to add along x (0: none); a caller that can take
// that many empty blocks adds them.  RDNA3_0 only (slots from the WGP count); GGML_CUDA_RDNA3_WAVE_PAD=0: off.
static inline int ggml_cuda_rdna3_wave_stall_pad(const dim3 & grid, const dim3 & block) {
#if defined(GGML_USE_HIP)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RDNA3_WAVE_PAD"); return e == nullptr || atoi(e) != 0; }();
    if (!on) {
        return 0;
    }
    const int64_t nthr = (int64_t) block.x * block.y * block.z;
    const int64_t wpb  = (nthr + 31) / 32;
    const int64_t gyz  = (int64_t) grid.y * grid.z;
    const int64_t nw   = (int64_t) grid.x * gyz * wpb;
    if (nw > 64*64) {   // past one load of any RDNA3_0 part (<= 64 WGPs): nothing to do (and no device lookup)
        return 0;
    }
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!GGML_CUDA_CC_IS_RDNA3_0(dev.cc)) {
        return 0;
    }
    // nsm is the WGP count on RDNA3 under HIP (48 on the 7900 XTX): 2 CUs x 2 SIMDs x 16 waves each
    const int64_t slots = (int64_t) dev.nsm * 64;
    if (nw >= slots - 32 && nw <= slots) {
        const int extra = (int) ((slots - nw)/(wpb * gyz) + 1);
        // GGML_CUDA_GRID_STALL_PAD_DEBUG=1 (the same switch as the gfx1201 pad): this band pad changes no arithmetic, so
        // the line is the only observation that an arm took it.
        static const bool debug = [] {
            const char * e = getenv("GGML_CUDA_GRID_STALL_PAD_DEBUG");
            return e != nullptr && atoi(e) != 0;
        }();
        if (debug) {
            GGML_LOG_INFO("grid-stall-pad: mmvq_rdna3_wave_pad grid=(%u,%u,%u) block=(%u,%u,%u): %lld waves of %lld -> +%d blocks\n",
                          grid.x, grid.y, grid.z, block.x, block.y, block.z, (long long) nw, (long long) slots, extra);
        }
        return extra;
    }
    return 0;
#else
    GGML_UNUSED(grid);
    GGML_UNUSED(block);
    return 0;
#endif
}

// BF16 src1 cache (GGML_CUDA_BF16_SRC1_CACHE=0: off), shared by the MMB / HC producers.
static inline bool ggml_cuda_bf16_src1_cache_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_BF16_SRC1_CACHE"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// Producer-written BF16 src1 (GGML_CUDA_BF16_PRODUCER, default 1; 0: off; 2: also verify every hit against the
// conversion it replaces, debug only, slow): the qwen4exp prefill producers of the cuBLAS/rocBLAS BF16 GEMM
// activations (dsv4_hc_post_rms's xn, dsv4_hc_pre's mixed stream) write the RNE BF16 copy in the same pass and leave
// it in bf16_src1_cache, so the GEMM skips its F32 -> BF16 pass.  The F32 output is always written too.
static inline int ggml_cuda_bf16_producer_mode() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_BF16_PRODUCER"); return e == nullptr ? 1 : atoi(e); }();
    return m;
}

// The qwen4exp prefill fusion DSV4_HC_POST -> RMS_NORM -> MUL(gamma) (norm.cu, ggml-cuda-try-fuse.cu).
// GGML_CUDA_HC_POST_RMS=0 disables it (the unfused three-op chain, byte-identical output).
static inline bool ggml_cuda_hc_post_rms_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_POST_RMS"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// Diagnostic only (never a behaviour switch): GGML_CUDA_HC_POST_RMS_DEBUG=1 logs one decision line per candidate
// node, fused or declined, so a gate can prove the fusion is live (and that an arm reached the range check).
static inline bool ggml_cuda_hc_post_rms_debug() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_POST_RMS_DEBUG"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// Upstream a38695013 moved the weight scale onto the matmul (ggml_mul_mat_ext; ggml_get_src_scale() is
// src[2+i] for MUL_MAT and src[3+i] for MUL_MAT_ID).  A fused arm that elides the matmul node elides the node
// that would have applied it (ggml_cuda_op_mul_mat_scale runs as that node's own forward pass), so a SCALED
// matmul may only enter an arm whose kernel applies the scale itself -- the matmul launchers (r415's plain
// fold) or a gate+up pair arm that threads it (r491, TODO #405).  Everything else declines: the plain chain
// plus the scale pass computes it exactly (it is a post-multiply of the output row).
static inline bool ggml_cuda_mm_scaled(const struct ggml_tensor * t) {
    return t != nullptr && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(t, 0) != nullptr;
}

// Whether a matmul's weight scale is in a form the fused epilogues can APPLY (TODO #405), i.e. whether a gate+up
// pair arm may thread it instead of declining.  True when there is nothing to apply.  The forms:
//   * dense MUL_MAT: per-tensor (a scalar) only.  The fused epilogues index the scale with the routed ids and
//     fall back to element 0 for a dense matmul, so a dense PER-CHANNEL scale (ggml_mul_mat_ext allows a vector
//     of a->ne[1]) has no index they can use -- e.g. gemma-4-26B-A4B QAT's per-expert router scale [n_expert],
//     which stays on the plain chain + scale pass;
//   * routed MUL_MAT_ID: per-tensor, or per-expert (one contiguous F32 value per expert of src0).  A
//     per-channel x per-expert scale is not threaded (mul_mat_scale_id can apply one; no kernel epilogue does);
//   * and only for the weight types whose fused kernel HAS the epilogue.  That is NVFP4 in mmvq (the fused MMVQ
//     gate kernel multiplies the reduced row, per-tensor or per-expert).  NOT F8_E4M3: the delivery's fused MMVF
//     arms admit F32/F16/BF16 only (mmvf.cu's epilogue has the F8 form, the delivery's matcher does not reach it),
//     and NOT the MMQ gate arms (the routed `has_gate` kernel applies no scale, and the dense interleaved form is
//     not instantiated here) -- those pairs keep the class decline.
// src[3+i] (the INPUT scale) is not part of this: no backend applies it (the CPU reference applies src[2+i]
// only), so both the fused and the plain chain ignore it.
static inline bool ggml_cuda_mm_scale_foldable(const struct ggml_tensor * t) {
    const struct ggml_tensor * s = ggml_get_src_scale(t, 0);
    if (s == nullptr) {
        return true;
    }
    if (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
        return false;
    }
    if (t->src[0]->type != GGML_TYPE_NVFP4) {
        return false;
    }
    if (ggml_is_scalar(s)) {
        return true;
    }
    return t->op == GGML_OP_MUL_MAT_ID && s->ne[0] == t->src[0]->ne[2] &&
           s->ne[1] == 1 && s->ne[2] == 1 && s->ne[3] == 1;
}
