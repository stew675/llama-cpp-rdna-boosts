// The delivery's NARROW device-side `common.cuh` additions, split out of it for build time.
//
// Same rule as `common-rdna-host.cuh` (read that header first): **`common.cuh` must never include this file**,
// and nothing here may be called from `common.cuh` itself.  These three are device helpers whose callers are
// `unary.cu` plus the two tile-kernel headers, so an edit rebuilds ~11 objects instead of 318.
#pragma once

#include "common.cuh"

template <typename T>
static __device__ __forceinline__ T ggml_cuda_nt_load(const T * p) {
    if constexpr (std::is_same<T, float>::value) {
        return GGML_CUDA_NT_LOAD(p);
    } else {
        return *p;
    }
}

// Pack the low (ll) or high (hh) 16 bits of two nv_bfloat162 into one nv_bfloat162.
// Used to pair BF16 values from two consecutive KV rows for v_dot2_f32_bf16 in the PV phase.
// The %2, %1 operand order was verified on RDNA3 (gfx1100), RDNA3.5 (gfx1151), and RDNA4 (gfx120x).
static __device__ __forceinline__ nv_bfloat162 ggml_cuda_bf16_perm_ll(const nv_bfloat162 v0, const nv_bfloat162 v1) {
#ifdef V_DOT2_F32_BF16_AVAILABLE
    nv_bfloat162 dst;
    asm volatile("v_perm_b32 %0, %2, %1, 0x05040100" : "=v"(dst) : "v"(v0), "v"(v1));
    return dst;
#else
    uint32_t a, b, r;
    memcpy(&a, &v0, sizeof(a));
    memcpy(&b, &v1, sizeof(b));
    r = (a & 0xFFFF) | (b << 16);
    nv_bfloat162 dst;
    memcpy(&dst, &r, sizeof(r));
    return dst;
#endif // V_DOT2_F32_BF16_AVAILABLE
}

static __device__ __forceinline__ nv_bfloat162 ggml_cuda_bf16_perm_hh(const nv_bfloat162 v0, const nv_bfloat162 v1) {
#ifdef V_DOT2_F32_BF16_AVAILABLE
    nv_bfloat162 dst;
    asm volatile("v_perm_b32 %0, %2, %1, 0x07060302" : "=v"(dst) : "v"(v0), "v"(v1));
    return dst;
#else
    uint32_t a, b, r;
    memcpy(&a, &v0, sizeof(a));
    memcpy(&b, &v1, sizeof(b));
    r = ((a >> 16) & 0xFFFF) | (b & 0xFFFF0000);
    nv_bfloat162 dst;
    memcpy(&dst, &r, sizeof(r));
    return dst;
#endif // V_DOT2_F32_BF16_AVAILABLE
}
