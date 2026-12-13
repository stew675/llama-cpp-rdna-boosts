#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdlib>
#include <memory>

#if defined(GGML_USE_HIP)
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#if defined(GGML_USE_MUSA)
#define GGML_COMMON_DECL_MUSA
#define GGML_COMMON_IMPL_MUSA
#endif
#endif

#include <array>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#elif defined(GGML_USE_MUSA)
#include "vendors/musa.h"
#else
#include "vendors/cuda.h"
#endif // defined(GGML_USE_HIP)

#include "ggml-common.h"


#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

#define WARP_SIZE 32
#define CUDART_HMAX   11070 // CUDA 11.7, min. ver. for which __hmax and __hmax2 are known to work (may be higher than needed)
#define CUDART_HMASK  12000 // CUDA 12.0, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_PASCAL          600
#define GGML_CUDA_CC_DP4A            610 // minimum compute capability for __dp4a, an intrinsic for byte-wise dot products
#define GGML_CUDA_CC_VOLTA           700
#define GGML_CUDA_CC_TURING          750
#define GGML_CUDA_CC_AMPERE          800
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_ORIN            870
#define GGML_CUDA_CC_ADA_LOVELACE    890
#define GGML_CUDA_CC_HOPPER          900
// While BW spans CC 1000, 1100 & 1200, we are integrating Tensor Core instructions available to 1200 family, see
// https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
#define GGML_CUDA_CC_BLACKWELL       1200
#define GGML_CUDA_CC_GB10            1210
#define GGML_CUDA_CC_RUBIN           1300
#define GGML_CUDA_CC_OFFSET_AMD      0x1000000
#define GGML_CUDA_CC_OFFSET_MTHREADS 0x0100000
#define GGML_CUDA_CC_IS_NVIDIA(cc)   (cc < GGML_CUDA_CC_OFFSET_MTHREADS)

// AMD
// GCN/CDNA, wave size is 64
#define GGML_CUDA_CC_GCN4       (GGML_CUDA_CC_OFFSET_AMD + 0x803)  // Tonga, Fiji, Polaris, minimum for fast fp16
#define GGML_CUDA_CC_VEGA       (GGML_CUDA_CC_OFFSET_AMD + 0x900)  // Vega56/64, minimum for fp16 dual issue
#define GGML_CUDA_CC_VEGA20     (GGML_CUDA_CC_OFFSET_AMD + 0x906)  // MI50/Radeon VII, minimum for dp4a
#define GGML_CUDA_CC_GFX909     (GGML_CUDA_CC_OFFSET_AMD + 0x909)  // GCN APU
#define GGML_CUDA_CC_GFX90C     (GGML_CUDA_CC_OFFSET_AMD + 0x90c)  // GCN APU
#define GGML_CUDA_CC_CDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x908)  // MI100, minimum for MFMA, acc registers
#define GGML_CUDA_CC_CDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x90a)  // MI210 (gfx90a), minimum acc register renaming
#define GGML_CUDA_CC_CDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x942)  // MI300
#define GGML_CUDA_CC_CDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x950)  // MI350X/MI355X

// RDNA removes MFMA, dp4a, xnack, acc registers, wave size is 32
#define GGML_CUDA_CC_RDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x1010) // RX 5000
#define GGML_CUDA_CC_RDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x1030) // RX 6000, minimum for dp4a
#define GGML_CUDA_CC_RDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x1100) // RX 7000, minimum for WMMA
#define GGML_CUDA_CC_RDNA3_5    (GGML_CUDA_CC_OFFSET_AMD + 0x1150) // AI 370, AI Max 395 laptops.
#define GGML_CUDA_CC_RDNA4_M    (GGML_CUDA_CC_OFFSET_AMD + 0x1170) // gfx117X
#define GGML_CUDA_CC_RDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x1200) // RX 9000

#define GGML_CUDA_CC_IS_AMD(cc)     (cc >= GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_RDNA(cc)    (cc >= GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_RDNA1(cc)   (cc >= GGML_CUDA_CC_RDNA1 && cc < GGML_CUDA_CC_RDNA2)
#define GGML_CUDA_CC_IS_RDNA2(cc)   (cc >= GGML_CUDA_CC_RDNA2 && cc < GGML_CUDA_CC_RDNA3)
#define GGML_CUDA_CC_IS_RDNA3_0(cc) (cc >= GGML_CUDA_CC_RDNA3 && cc < GGML_CUDA_CC_RDNA3_5)
#define GGML_CUDA_CC_IS_RDNA3_5(cc) (cc >= GGML_CUDA_CC_RDNA3_5 && cc < GGML_CUDA_CC_RDNA4_M)
#define GGML_CUDA_CC_IS_RDNA3(cc)   (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))
#define GGML_CUDA_CC_IS_RDNA4_M(cc) (cc >= GGML_CUDA_CC_RDNA4_M && cc < GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_RDNA4(cc)   (cc >= GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_GFX1151(cc)  (cc == (GGML_CUDA_CC_OFFSET_AMD + 0x1151))
#define GGML_CUDA_CC_IS_GCN_APU(cc) ((cc) == GGML_CUDA_CC_GFX909 || (cc) == GGML_CUDA_CC_GFX90C)
#define GGML_CUDA_CC_IS_GCN(cc)     ((cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_CDNA1) || GGML_CUDA_CC_IS_GCN_APU(cc))
#define GGML_CUDA_CC_IS_CDNA(cc)    (!GGML_CUDA_CC_IS_GCN_APU(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_CDNA1(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_CDNA2)
#define GGML_CUDA_CC_IS_CDNA2(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA2 && cc < GGML_CUDA_CC_CDNA3)
#define GGML_CUDA_CC_IS_CDNA3(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA3 && cc < GGML_CUDA_CC_CDNA4)
#define GGML_CUDA_CC_IS_CDNA4(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA4 && cc < GGML_CUDA_CC_RDNA1)

// Moore Threads
#define MUSART_HMASK 40300 // MUSA rc4.3, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_QY1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x210) // MTT S80, MTT S3000
#define GGML_CUDA_CC_QY2 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x220) // MTT S4000
#define GGML_CUDA_CC_PH1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x310) // MTT S5000

#define GGML_CUDA_CC_IS_MTHREADS(cc) (cc >= GGML_CUDA_CC_OFFSET_MTHREADS && cc < GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_QY1(cc)      (cc >= GGML_CUDA_CC_QY1 && cc < GGML_CUDA_CC_QY2)
#define GGML_CUDA_CC_IS_QY2(cc)      (cc >= GGML_CUDA_CC_QY2 && cc < GGML_CUDA_CC_PH1)
#define GGML_CUDA_CC_IS_PH1(cc)      (cc >= GGML_CUDA_CC_PH1)

#if !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)
#    define GGML_CUDA_USE_CUB
#endif  // !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)

// PDL host-side support (cudaLaunchKernelEx) requires CUDART >= 11.8.
// However, this has been bugged in CTK < 12.3 for MSVC builds, see
// https://github.com/ggml-org/llama.cpp/pull/22522#discussion_r3302393293
// __CUDA_ARCH__  is undefined in host passes; GPU arch check happens in device-side code.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))
#    define GGML_CUDA_USE_PDL
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))

constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
#ifndef GGML_USE_HIP
    __syncwarp();
#endif // GGML_USE_HIP
}

static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    GGML_UNUSED(p);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaGridDependencySynchronize();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaTriggerProgrammaticLaunchCompletion();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// PDL and __restrict__ need to be mutually exclusive, see https://github.com/ggml-org/llama.cpp/pull/24030
# if (defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER)
# define GGML_CUDA_RESTRICT
# else
# define GGML_CUDA_RESTRICT __restrict__
# endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

// Non-temporal (streaming) load/store for pure-streaming kernels: it keeps the access out of the
// L2/MALL that the surrounding weight GEMMs need (see the WIP mmb-general notes).
//
// The builtins are CLANG's (HIP, MUSA and clang-CUDA).  nvcc has no equivalent, so a non-clang
// compiler takes a plain access: the hint is a cache policy and never a value, so the staged bytes
// are identical either way and no arithmetic moves -- a compiler without the builtin loses the hint,
// never the result.  This matters because a hybrid HIP+CUDA tree compiles this same directory with
// BOTH compilers (GGML_USE_HIP is set per backend target, so nvcc sees the macros' other branch);
// GitHub issue #451 is the report that a bare builtin here made the delivery unbuildable by nvcc.
#if defined(__clang__)
#    define GGML_CUDA_NT_LOAD(p)     __builtin_nontemporal_load(p)
#    define GGML_CUDA_NT_STORE(v, p) __builtin_nontemporal_store(v, p)
#else
#    define GGML_CUDA_NT_LOAD(p)     (*(p))
#    define GGML_CUDA_NT_STORE(v, p) (*(p) = (v))
#endif

// The builtin only accepts pointers to builtin scalar/vector types, so wrapper types (__half,
// bfloat16, float4, ...) fall back to a normal access -- a templated kernel therefore takes the hint
// on its f32 path only, which is the path these activations use.

#ifdef __CUDA_ARCH_LIST__
constexpr bool ggml_cuda_has_arch_impl(int) {
    return false;
}

template<class ... Archs>
constexpr bool ggml_cuda_has_arch_impl(const int arch, const int first, Archs... rest) {
    return arch == first || ggml_cuda_has_arch_impl(arch, rest...);
}

constexpr bool ggml_cuda_has_arch(const int arch) {
    return ggml_cuda_has_arch_impl(arch, __CUDA_ARCH_LIST__);
}

constexpr int ggml_cuda_highest_compiled_arch_impl(const int /*arch*/, const int cur) {
    if (cur == 0) {
        return -1;
    }
    return cur;
}

template<class ... Archs>
constexpr int ggml_cuda_highest_compiled_arch_impl(const int arch, const int cur, const int first, Archs... rest) {
    if (first <= arch && first > cur) {
        return ggml_cuda_highest_compiled_arch_impl(arch, first, rest...);
    } else {
        return ggml_cuda_highest_compiled_arch_impl(arch, cur, rest...);
    }
}

constexpr int ggml_cuda_highest_compiled_arch(const int arch) {
    return ggml_cuda_highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
static int ggml_cuda_highest_compiled_arch(const int arch) {
    return arch;
}
#endif // __CUDA_ARCH_LIST__

// ---------------------------------------------------------------------------------------------------------

#define MATRIX_ROW_PADDING 512 // last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses

#define GGML_CUDA_MAX_STREAMS 8

// Stream-number layout (`TODO` #283).  Index 0 is the compute stream; the COPY streams are the next range,
// and the concurrent-graph BRANCH streams come after them:
//
//   0                          the compute stream (`curr_stream_no` 0)
//   1 .. 4                     copy streams: `copy_stream()` is index 1 -- load-bearing, every staging fill,
//                              `stage_gather` and the pool fill use it, and a fill chain must stay on ONE
//                              stream (INVARIANTS) -- and 2 .. 4 are reserved for a multi-copy-stream fill
//                              (`wip/expert-transfer-engine/0002`, `MOE_STAGE_COPY_STREAMS` clamps to 4)
//   5 .. 7                     `GGML_CUDA_GRAPH_OPT`'s concurrent fork/join branch streams
//
// The two ranges are disjoint BY CONSTRUCTION, which is the point: the fork/join scheduler used to map a
// branch to `stream(device, branch_idx + 1)`, so branch 0 landed on `copy_stream()` and a split's whole-table
// upload queued behind branch compute -- and the join event was recorded on that same stream, so the step
// waited for the fill chain.  Never map a branch onto a copy index; `ggml_cuda_is_copy_stream_index()` is
// asserted at both the mapping and the selection site.
#define GGML_CUDA_STREAM_COPY_BASE    1
#define GGML_CUDA_STREAM_COPY_COUNT   4
#define GGML_CUDA_STREAM_BRANCH_BASE  (GGML_CUDA_STREAM_COPY_BASE + GGML_CUDA_STREAM_COPY_COUNT)
#define GGML_CUDA_STREAM_BRANCH_COUNT 3

static_assert(GGML_CUDA_STREAM_BRANCH_BASE + GGML_CUDA_STREAM_BRANCH_COUNT <= GGML_CUDA_MAX_STREAMS,
              "the copy-stream and branch-stream ranges must fit GGML_CUDA_MAX_STREAMS");

static inline bool ggml_cuda_is_copy_stream_index(int stream_no) {
    return stream_no >= GGML_CUDA_STREAM_COPY_BASE &&
           stream_no <  GGML_CUDA_STREAM_BRANCH_BASE;
}

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg);

#define CUDA_CHECK_GEN(err, success, error_fn)                                      \
     do {                                                                           \
        auto err_ = (err);                                                          \
        if (err_ != (success)) {                                                    \
            ggml_cuda_error(#err, __func__, __FILE__, __LINE__, error_fn(err_));    \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(err) CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)


#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

#if !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)
#else
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) \
        do {                                             \
            GGML_UNUSED(nbytes);                         \
        } while (0)
#endif // !defined(GGML_USE_HIP)

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
#define GGML_CUDA_ASSUME(x) __builtin_assume(x)
#else
#define GGML_CUDA_ASSUME(x)
#endif // CUDART_VERSION >= 11010

#if (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))
#define GGML_USE_VMM
#endif // (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
#define FP16_AVAILABLE
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL

#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
#define FAST_FP16_AVAILABLE
#endif // defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610

#if defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)
#define AMD_MFMA_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)

#if defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))
#define AMD_WMMA_128B_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define AMD_WMMA_256B_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

#if defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif // defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

// The Volta instructions are in principle available on Turing or newer but they are effectively unusable:
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
#define VOLTA_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
#define TURING_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define AMPERE_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN
#    define BLACKWELL_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)
#define FLASH_ATTN_AVAILABLE
#endif // !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)

static bool fp16_available(const int cc) {
    return ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_PASCAL ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fast_fp16_available(const int cc) {
    return GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_NVIDIA(cc) && fp16_available(cc) && ggml_cuda_highest_compiled_arch(cc) != 610) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && fp16_available(cc));
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_fp16_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc != 610) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fp16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_bf16_hardware_available(const int cc) {
        return (GGML_CUDA_CC_IS_AMD(cc) && (cc >= GGML_CUDA_CC_RDNA3 || GGML_CUDA_CC_IS_CDNA(cc)))
            || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
}

static bool bf16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) ||
        GGML_CUDA_CC_IS_CDNA(cc) || cc >= GGML_CUDA_CC_RDNA3 ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fp32_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_CDNA(cc);
}

static bool amd_mfma_available(const int cc) {
#if !defined(GGML_HIP_NO_MMQ_MFMA)
    return GGML_CUDA_CC_IS_CDNA(cc);
#else
    return false;
#endif //!defined(GGML_HIP_NO_MMQ_MFMA)
}

static bool amd_wmma_available(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static bool volta_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;
}

static bool turing_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;
}

static bool ampere_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool cp_async_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool blackwell_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL &&
           ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_RUBIN;
}

static bool fp8_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE && cc < GGML_CUDA_CC_RUBIN;
}

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}


static constexpr __device__ int ggml_cuda_get_physical_warp_size() {
#if defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    return 64;
#else
    return 32;
#endif // defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
}

// Maximum number of bytes that can be copied in a single instruction.
static constexpr __device__ int ggml_cuda_get_max_cpy_bytes() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 16;
#else
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return 16;
#else
    return 8;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

[[noreturn]]
static __device__ void no_device_code(
    const char * file_name, const int line, const char * function_name, const int arch, const char * arch_list) {

#if defined(GGML_USE_HIP)
    printf("%s:%d: ERROR: HIP kernel %s has no device code compatible with HIP arch %d.\n",
           file_name, line, function_name, arch);
    GGML_UNUSED(arch_list);
#else
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. ggml-cuda.cu was compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
#endif // defined(GGML_USE_HIP)
    __trap();

    GGML_UNUSED(no_device_code); // suppress unused function warning
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE //GGML_ABORT("NO_DEVICE_CODE not valid in host code.")
#endif // __CUDA_ARCH__

// The compiler is always able to unroll loops if they contain continue expressions.
// In such cases loop unrolling can still be achieved via recursion:
template <int n>
struct ggml_cuda_unroll {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        ggml_cuda_unroll<n - 1>{}(f, args...);
    }
};

template <>
struct ggml_cuda_unroll<1> {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(0, args...);
    }
};

// ---- the warp SUM-reduction implementation selector: ONE choice for EVERY call site ---------------
// Three implementations of the warp sum reduction live here and exactly one is compiled per build, so
// no kernel can mix two reduction orders -- two arms are two different fp32 associations, not a style:
//
//   * the delivery's DPP XOR butterfly (the DEFAULT on RDNA3/RDNA4, `GGML_CUDA_DPP_XOR` below): the XOR
//     butterfly with DPP `row_xmask` for offsets 1-8 and `permlanex16` for 16, i.e. the same partner,
//     the same offset and the same ORDER as `__shfl_xor` (16,8,4,2,1), so it is bit-identical to it;
//   * upstream's `ec3dac264` ddp/ds_swizzle arm (`-DGGML_HIP_WARP_REDUCE_UPSTREAM`): quad_perm for the
//     offsets 1-2, `row_half_mirror` for 4, `row_ror:8` for 8, `ds_swizzle` swap16 for 16 on wave32 and
//     `row_bcast`+`wave_ror:1` on wave64.  The same butterfly with the offsets applied in the OPPOSITE
//     order (1,2,4,8,16), so its result differs from the delivery's in the last bits.  OFF by default
//     (`DECISIONS.md` D107): promoted only on a measured win, measured per device count;
//   * the plain `__shfl_xor` loop: every non-HIP backend, and what `-DGGML_HIP_NO_DPP_XOR` selects.  That
//     macro means "restore __shfl_xor" and therefore wins over the arm above.
//
// `only_lane0_is_used` is upstream's `ec3dac264` capability.  It is honoured by upstream's arm (the wave64
// lane-0 shortcut) and accepted as a NO-OP by the other two, which already leave every lane with the correct
// result -- a superset of "lane 0 only".  The choice is build-time on purpose: a device-side RUNTIME gate for
// these reductions was implemented once and reproducibly wedged the FA prefill at ~4096 tokens with MTP
// (`ENVIRONMENT.md` §14), so this is a compile-time gate and nothing here reads the environment.
#if defined(GGML_USE_HIP) && defined(GGML_HIP_WARP_REDUCE_UPSTREAM) && !defined(GGML_HIP_NO_DPP_XOR)
#define GGML_CUDA_WARP_REDUCE_UPSTREAM 1
#endif

// RDNA3/RDNA4 (wave32): the XOR lane exchange of the warp butterflies via DPP (row_xmask for offsets 1-8,
// permlanex16 for 16) instead of __shfl_xor (an LDS ds_bpermute each).  It moves the same value from the same lane,
// so every reduction keeps its exact order and result.  GGML_HIP_NO_DPP_XOR at build time restores __shfl_xor.
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4)) && !defined(GGML_HIP_NO_DPP_XOR)
#define GGML_CUDA_DPP_XOR 1
template <int offset>
static __device__ __forceinline__ int ggml_cuda_xor_lane(int x) {
    static_assert(offset == 16 || (offset >= 1 && offset <= 8), "wave32 xor offset");
    if constexpr (offset == 16) {
        return __builtin_amdgcn_permlanex16(0, x, 0x76543210, 0xfedcba98, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, x, 0x160 | offset, 0xF, 0xF, false);
    }
}
template <int offset>
static __device__ __forceinline__ float ggml_cuda_xor_lane(float x) {
    return __int_as_float(ggml_cuda_xor_lane<offset>(__float_as_int(x)));
}
#endif // GGML_CUDA_DPP_XOR

// If only_lane0_is_used is set to true, then the performance can be better but only lane 0 is guaranteed to have the correct result.
template<typename T, int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
#if defined(GGML_CUDA_WARP_REDUCE_UPSTREAM)
    // upstream's arm (ec3dac264) -- offsets applied 1,2,4,8,16
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size()) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "width must be a power of two between 2 and 64");
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
        if constexpr (width >= 4) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
        }
        if constexpr (width >= 8) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
        }
        if constexpr (width >= 16) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
        }
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
            if constexpr (only_lane0_is_used) {
                return ggml_hip_dpp_update<GGML_HIP_DPP_WAVE_ROR_1>(x);
            } else {
                return ggml_cuda_shfl(x, 63, 64);
            }
        }
        if constexpr (width == 32) {
            return x + ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x);
        }
        return x;
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width);
        }
        return x;
    }
#elif defined(GGML_CUDA_DPP_XOR)
    // the delivery's arm (default) -- offsets applied 16,8,4,2,1, i.e. __shfl_xor's own order
    static_assert(width <= 32, "wave32 DPP butterfly");
    GGML_UNUSED(only_lane0_is_used); // this arm already leaves every lane with the correct result
    if constexpr (width >= 32) { x += ggml_cuda_xor_lane<16>(x); }
    if constexpr (width >= 16) { x += ggml_cuda_xor_lane<8>(x); }
    if constexpr (width >= 8)  { x += ggml_cuda_xor_lane<4>(x); }
    if constexpr (width >= 4)  { x += ggml_cuda_xor_lane<2>(x); }
    if constexpr (width >= 2)  { x += ggml_cuda_xor_lane<1>(x); }
    return x;
#else
    // __shfl_xor -- every non-HIP backend, and -DGGML_HIP_NO_DPP_XOR
    GGML_UNUSED(only_lane0_is_used); // every lane receives the correct result
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += ggml_cuda_shfl_xor(x, offset, width);
    }
    return x;
#endif
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
#else
    return warp_reduce_sum_impl<int, width, only_lane0_is_used>(x);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, only_lane0_is_used>(x);
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
    a.x = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.x);
    a.y = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.y);
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#if defined(GGML_CUDA_DPP_XOR)
    static_assert(width <= 32, "wave32 DPP butterfly");
    if constexpr (width >= 32) { x = fmaxf(x, ggml_cuda_xor_lane<16>(x)); }
    if constexpr (width >= 16) { x = fmaxf(x, ggml_cuda_xor_lane<8>(x)); }
    if constexpr (width >= 8)  { x = fmaxf(x, ggml_cuda_xor_lane<4>(x)); }
    if constexpr (width >= 4)  { x = fmaxf(x, ggml_cuda_xor_lane<2>(x)); }
    if constexpr (width >= 2)  { x = fmaxf(x, ggml_cuda_xor_lane<1>(x)); }
    return x;
#else
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
#endif // GGML_CUDA_DPP_XOR
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    static_assert(width <= ggml_cuda_get_physical_warp_size(), "width must not exceed the physical warp size");
#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, float> && (width == 32 || width == 64)) {
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_1, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_2, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_4, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_8, 0xf, false>(x);

#if defined(GCN) || defined(CDNA)
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa, false>(x);
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc, false>(x);
        }
#else
        // Propagate the previous 16-lane row sum to rows 1 and 3.
        const float sum_16 = __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0xffffffffu, 0xffffffffu, false, false));
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xa, false>(sum_16);

        if constexpr (width == 64) {
            // Propagate the lower 32-lane sum to rows 2 and 3.
            const float sum_32 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 31));
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xc, false>(sum_32);
        }
#endif // defined(GCN) || defined(CDNA)
        return x;
    }
#endif // defined(GGML_USE_HIP)
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(GGML_USE_HIP)
#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)
    c = __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);
#elif defined(RDNA1) || defined(__gfx900__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b)
    );
#else
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    c += va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
    return c;

#else // defined(GGML_USE_HIP)

#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    return __dp4a(a, b, c);
#else // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)

#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float v, const float u) {
    acc += v*u;
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float2 v, const float2 u) {
    acc += v.x*u.x;
    acc += v.y*u.y;
}

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))
#define V_DOT2_F32_F16_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const half2 v, const half2 u) {
#ifdef V_DOT2_F32_F16_AVAILABLE
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(v*u);
    acc += tmp.x + tmp.y;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    acc += tmpv.x * tmpu.x;
    acc += tmpv.y * tmpu.y;
#endif // FAST_FP16_AVAILABLE
#endif // V_DOT2_F32_F16_AVAILABLE
}

#if defined(GGML_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__))
#define V_DOT2_F32_BF16_AVAILABLE
#endif // defined(GGML_USE_HIP) && RDNA3/RDNA3.5/RDNA4 targets

// Two BF16 products plus an FP32 add per instruction on RDNA3+; scalar FP32 math otherwise
// (compile-only fallback: the native-BF16 path is never instantiated without the instruction).
static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const nv_bfloat162 v, const nv_bfloat162 u) {
#ifdef V_DOT2_F32_BF16_AVAILABLE
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
    const float2 tmpv = make_float2(__bfloat162float(__low2bfloat16(v)), __bfloat162float(__high2bfloat16(v)));
    const float2 tmpu = make_float2(__bfloat162float(__low2bfloat16(u)), __bfloat162float(__high2bfloat16(u)));
    acc += tmpv.x * tmpu.x;
    acc += tmpv.y * tmpu.y;
#endif // V_DOT2_F32_BF16_AVAILABLE
}



static __device__ __forceinline__ void ggml_cuda_mad(half2 & acc, const half2 v, const half2 u) {
#ifdef FAST_FP16_AVAILABLE
    acc += v*u;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    float2 tmpacc = __half22float2(acc);
    tmpacc.x += tmpv.x * tmpu.x;
    tmpacc.y += tmpv.y * tmpu.y;
    acc = make_half2(tmpacc.x, tmpacc.y);
#endif // FAST_FP16_AVAILABLE
}

// Aligned memory transfers of 8/16 bytes can be faster than 2 transfers with 4 bytes, especially on AMD.
// Important: do not use this function if dst and src both point at registers.
//     Due to the strict aliasing rule the compiler can do incorrect optimizations if src and dst have different types.
//     The function is intended for copies between registers and SRAM/VRAM to make the compiler emit the right instructions.
//     If dst and src point at different address spaces then they are guaranteed to not be aliased.
// With PDL the source may be written by the previous kernel, __restrict__ would let the compiler hoist the load
//     above ggml_cuda_pdl_sync() as a read-only (non-coherent) load, see GGML_CUDA_RESTRICT.
template <int nbytes, int alignment = 0>
static __device__ __forceinline__ void ggml_cuda_memcpy_1(void * GGML_CUDA_RESTRICT dst, const void * GGML_CUDA_RESTRICT src) {
    static_assert(
        nbytes <= ggml_cuda_get_max_cpy_bytes() || alignment == 0,
        "You are misusing the alignment parameter for ggml_cuda_memcpy_1. "
        "The intent is for the parameter is only as a workaround if either one of the pointers is not properly aligned. "
        "If you use it to do more bytes per copy than ggml_cuda_max_cpy_bytes() the reads and writes may not be coalesced. "
        "Call ggml_cuda_memcpy_1 in a loop instead.");
    if constexpr (alignment != 0) {
        static_assert(nbytes % alignment == 0, "bad alignment");
    }
    constexpr int nb_per_cpy = alignment == 0 ? nbytes : alignment;

#pragma unroll
    for (int i = 0; i < nbytes/nb_per_cpy; ++i) {
        if constexpr (nb_per_cpy == 1) {
            ((char *) dst)[i] = ((const char *) src)[i];
        } else if constexpr (nb_per_cpy == 2) {
            ((short *) dst)[i] = ((const short *) src)[i];
        } else if constexpr (nb_per_cpy == 4) {
            ((int *) dst)[i] = ((const int *) src)[i];
        } else if constexpr (nb_per_cpy == 8) {
            ((int2 *) dst)[i] = ((const int2 *) src)[i];
        } else if constexpr (nb_per_cpy == 16) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        } else {
            static_assert(nbytes == 0 && nbytes == -1, "bad nbytes");
        }
    }
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12050
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE)
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf).
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf);
#else
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#else
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
#endif // defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
}

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}

// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
static const uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
        if (L == 32) {
            // Shifting uint32_t by 32 to the right is undefined behavior.
            // On NVIDIA it will produce 0.
            // On AMD the value by which is shifted is masked with & 31 so it is shifting by 0 bits.
            GGML_ABORT("undefined behavior in fastdiv");
        }
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return make_uint3(mp, L, d);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

// Calculate both division and modulo at once, returns <n/divisor, n%divisor>
static __device__ __forceinline__ uint2 fast_div_modulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    const uint32_t mod_val = n - div_val * fastdiv_values.z;
    return make_uint2(div_val, mod_val);
}

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ float get_alibi_slope(
    const float max_bias, const uint32_t h, const uint32_t n_head_log2, const float m0, const float m1
) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

    return powf(base, exph);
}

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

//////////////////////

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    // r410 (issue #415): the INVERSE of `devices[].physical_device` -- for each runtime (HIP/CUDA) device
    // ORDINAL, the position of that device in `devices[]`, or -1 when this backend library does not serve it.
    // The whole library indexes devices by TABLE POSITION (`ctx->device`, `devices[i]`, a buffer type's
    // `device`), while the runtime's own API (`cudaGetDevice`, `cudaSetDevice`, `cudaMemcpyPeerAsync`, ...)
    // speaks ordinals.  A per-arch variant library filters this table (r401), so the two diverge.  Built once
    // in `ggml_cuda_init()`; `ggml_cuda_get_device()` reads it.  With one library serving the whole visible
    // set -- a plain source build -- every ordinal maps to itself.
    int physical_to_device[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

// `device` is always a TABLE POSITION (an index into `ggml_cuda_info().devices[]`), never a runtime ordinal;
// the HIP/CUDA runtime is addressed by `ggml_cuda_get_physical_device()`.
void ggml_cuda_set_device(int device);
// the CURRENT device as a table position (the runtime reports an ordinal, translated here)
int ggml_cuda_get_device();

bool ggml_cuda_pool_debug_enabled();

// Incremented whenever memory that captured graphs may reference is returned to the driver: the pools'
// cached temporaries and the per-context scratch buffers that grow by free + malloc (FA prefill staging,
// the H2D staging transport).  Graphs captured under an older generation are recaptured before their next replay.
uint64_t ggml_cuda_graph_mem_gen(int device);
void     ggml_cuda_graph_mem_freed(int device);

// wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.2/§2.5): the overlapped KV stage.
//
// The windowed KV's spilled leading cells are read IN PLACE over PCIe by the attention kernel, fully exposed
// (28.2 -> 15.3 t/s at 63 k on a 27B).  The stage prefetches a KV layer's spilled prefix into a small device
// ring with the copy engine, one layer ahead, from the pinned `thp` mirror; the attention then reads a
// PREFIX of each operand from the ring and the rest from the region.  The bytes are identical, so the claim
// is exactness (KLD 0.000000) rather than bit-identical-by-luck text.
//
// The three entries below are the whole interface `launch_fattn` needs (defined in ggml-cuda.cu):
//
//   begin()  -- resolve the launch to its layer + ring slot, wait for that slot's fill and hand the kernel
//               the stage bases.  Returns false, with the out-params empty, whenever the stage does not
//               apply -- which is EVERY launch of every default run (no registry entry, no ring, no spill),
//               and always a silent today's-path, never an abort.
//   end()    -- call AFTER the kernel is enqueued: mark the slot consumed and issue the fill for the next
//               KV layer (the §2.2 protocol).
//   capture_close() -- see the definition: ROCm refuses a capture whose forked copy stream was never
//               RE-JOINED, and the last fill's reader is the next step.
struct ggml_backend_cuda_context;
bool ggml_cuda_kv_stage_begin(ggml_backend_cuda_context & cuda_ctx, const void * k_data, const void * v_data,
        int64_t n_kv_rows, const char ** k_stage, const char ** v_stage, int * n_stage);
void ggml_cuda_kv_stage_end(ggml_backend_cuda_context & cuda_ctx);
bool ggml_cuda_kv_stage_graphs_declined();
void ggml_cuda_kv_stage_capture_begin(ggml_backend_cuda_context * cuda_ctx);
void ggml_cuda_kv_stage_capture_close(ggml_backend_cuda_context * cuda_ctx);

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;

    // Is [`ptr`, `ptr` + `size`) the pool's NEWEST live allocation, i.e. does it END at the pool's top?
    // `ggml_cuda_pool_vmm` is a bump stack whose `free` asserts LIFO, so a *cached* block (the per-graph caches
    // below) may only be released when nothing was allocated above it.  The caches cannot know that (`pool_stack`
    // tracks only its own entries, while every plain `ggml_cuda_pool_alloc` is invisible to it), so the pool
    // answers.  `true` is the honest default for the pools that tolerate an arbitrary free order (legacy, debug).
    virtual bool is_newest(const void * /*ptr*/, size_t /*size*/) const { return true; }

    // wip/slab-transient-absorption (step 2b): the "pinned / never wide" escape hatch.  While the slab's
    // wide (prefill) band is armed, a large pool allocation is served from it instead of the pool; the band
    // is RELEASED at the prefill -> decode transition (its bytes go back to the arena), so anything that
    // must outlive one graph -- the MMB activation cache/slots, the allreduce BF16 scratch -- must opt out
    // or it would be a use-after-free.  Returns the PREVIOUS state so a guard can restore it.
    virtual bool set_wide_routing(bool /*on*/) { return true; }
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};

// wip/slab-transient-absorption (step 2b): pin a pool against the wide-phase redirect for the lifetime of
// the guard.  Hold one across an allocation whose block outlives the graph that made it (a retained cache,
// a scratch held across sub-launches); the pin only has to cover the alloc, so a per-call guard is enough.
struct ggml_cuda_pool_wide_pin {
    ggml_cuda_pool * pool = nullptr;
    bool             prev = true;

    explicit ggml_cuda_pool_wide_pin(ggml_cuda_pool & p) : pool(&p), prev(p.set_wide_routing(false)) {
    }
    ~ggml_cuda_pool_wide_pin() {
        if (pool != nullptr) {
            pool->set_wide_routing(prev);
        }
    }
    ggml_cuda_pool_wide_pin(const ggml_cuda_pool_wide_pin &) = delete;
    ggml_cuda_pool_wide_pin & operator=(const ggml_cuda_pool_wide_pin &) = delete;
};



// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// Cache key for the per-context CUDA/HIP graph cache: one graph per
// (first graph node, token count, weight identity, structural signature).  Decode (1 token) and the
// speculative verify widths (2..MMVQ_MAX_BATCH_SIZE) therefore each keep their own captured graph
// instead of invalidating one another's warmup when the batch width changes, and so do the per-layer
// subgraphs a split mode hands over (see `ggml_cuda_graph_get_key`): the key only *selects* an entry, a
// replay still requires `ggml_cuda_graph_update_required` to find every node unchanged, so a collision
// costs a recapture and never a mismatched replay.
struct ggml_cuda_graph_key {
    const void * first_node_ptr;
    int64_t      n_tokens;
    // The data of the first device-resident weight the subgraph reads (fallback: nodes[0]->src[0]), and a
    // cheap structural signature (node count, the first node's geometry/source, the last node's data, the
    // first/last node names).  Under a split mode every layer's subgraph can begin on the same activation
    // buffer, so without these a whole graph of layers shares one cache entry.  See ggml_cuda_graph_get_key.
    const void * first_weight_ptr = nullptr;
    uint64_t     shape_sig        = 0;

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node_ptr  == other.first_node_ptr  &&
               n_tokens        == other.n_tokens        &&
               first_weight_ptr == other.first_weight_ptr &&
               shape_sig       == other.shape_sig;
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & k) const {
        size_t h = std::hash<const void *>()(k.first_node_ptr);
        h ^= std::hash<int64_t>()(k.n_tokens) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<const void *>()(k.first_weight_ptr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>()(k.shape_sig) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};
// fit-slab-accounting revival (G4, issue #117): is the movable-boundary slab live on this device?  The
// H2D staging transport consults it before growing -- see `h2d_stage_buffer` in this header.  Defined in
// ggml-cuda.cu (declared in ggml-cuda-vmm.h, which this header does not include).
bool ggml_cuda_slab_active(int device);

// wip/slab-ring-region: the slab's reserved, non-evictable stage region (defined in ggml-cuda.cu; declared in
// ggml-cuda-vmm.h, which this header does not include).  `h2d_stage_buffer` serves a slot from the hole when
// it exists, falling back to cudaMalloc otherwise.
void * ggml_cuda_slab_arena_alloc_transient(int device, size_t size);
// wip/flash-next-prefill: reset the transport region's bump cursor; call ONLY when no stage slot is live.  A slot
// block sits inside the work band, which `arena_free` cannot reclaim, so this is what makes the region reusable
// across the many prefills one server process issues.
void   ggml_cuda_slab_transport_reset(int device);
size_t ggml_cuda_slab_stage_slot_capacity(int device);
size_t ggml_cuda_slab_stage_region(int device);   // wip/flash-next-prefill: the CARVED region (0 = none)
void   ggml_cuda_slab_stage_set(int device, bool arm);
// wip/slab-transient-absorption: the wide-phase auxiliary region (the FA prefill staging arena's home),
// bump-allocated above the live work boundary and released at the prefill -> decode transition.
void * ggml_cuda_slab_wide_aux_alloc(int device, size_t size, size_t * gen_out);
void   ggml_cuda_slab_wide_aux_free(int device, void * ptr, size_t size);
bool   ggml_cuda_slab_wide_available(int device);
size_t ggml_cuda_slab_wide_aux_gen(int device);
void   ggml_cuda_slab_log_stats(int device, const char * tag);
// GGML_CUDA_SLAB_STATS (diagnostic): is the slab's steady-state accounting on?  Read once: several of the
// callers are per-op (issue #273's getenv audit).
static inline bool ggml_cuda_slab_stats_on() {
    static const bool on = getenv("GGML_CUDA_SLAB_STATS") != nullptr;
    return on;
}
// wip/slab-transient-absorption (F5, step 0): the transport region was REQUESTED for this model (staging can still
// be disabled with `GGML_SCHED_STAGE=0`).  When it was requested but could not be carved, a shortfall must not
// silently fall back outside the slab.
bool   ggml_cuda_slab_stage_requested();

// wip/slab-ring-region (issue #164): the transport region's cap (bytes), published by `llama_context` (1/4 of the
// smallest staging device's VRAM) before the slab is created.  The region itself is one buffer x the pipeline's
// depth.
size_t ggml_cuda_h2d_stage_cap_bytes();
void   ggml_cuda_h2d_stage_cap_set(size_t bytes);

// The per-operand cap GGML_CUDA_FA_STAGE_MAX_MB resolves to (0 = unbounded): a staging request
// larger than this is not staged at all.  Shared by launch_fattn and the --fit accounting of the
// staging arena (ggml_backend_cuda_fattn_stage_bound).
static inline size_t ggml_cuda_fattn_stage_max_bytes() {
    static const size_t stage_max_bytes = []() {
        const char * e = getenv("GGML_CUDA_FA_STAGE_MAX_MB");
        return (size_t) (e ? atoll(e) : 512) << 20;
    }();
    return stage_max_bytes;
}


static inline bool ggml_cuda_grid_stall_pad(const dim3 & grid, const dim3 & block,
                                            const char * site = nullptr, const int64_t pad_blocks = 1) {
#if defined(GGML_USE_HIP)
    // -1 unset: RDNA4 only (the arch test is below, so only a launch that would really pad reads the device);
    //  0: off on every arch;  otherwise: forced on every arch (an A/B or a box whose stall is not RDNA4).
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_GRID_STALL_PAD");
        return e == nullptr ? -1 : atoi(e);
    }();
    if (mode == 0) {
        return false;
    }
    const int64_t nblk = (int64_t) grid.x * grid.y * grid.z;
    const int64_t nthr = (int64_t) block.x * block.y * block.z;
    if (nblk <= 0 || (nblk % 256 != 0 && (nblk * nthr) % 65536 != 0)) {
        return false;
    }
    if (mode < 0 && !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    static const bool debug = [] {
        const char * e = getenv("GGML_CUDA_GRID_STALL_PAD_DEBUG");
        return e != nullptr && atoi(e) != 0;
    }();
    const int64_t nblk_pad = nblk + pad_blocks;
    if (nblk_pad % 256 == 0 || (nblk_pad * nthr) % 65536 == 0) {
        // A one-step pad adds a multiple of 256 blocks (a grid.x that is itself one): this launch cannot be padded
        // off the stall without adding a dimension, so do not spend an empty block row on it.
        if (debug) {
            GGML_LOG_INFO("grid-stall-pad: %s grid=(%u,%u,%u) %lld blocks: NO pad possible (+%lld keeps the multiple)\n",
                          site ? site : "?", grid.x, grid.y, grid.z, (long long) nblk, (long long) pad_blocks);
        }
        return false;
    }
    if (debug) {
        GGML_LOG_INFO("grid-stall-pad: %s grid=(%u,%u,%u) block=(%u,%u,%u): %lld -> %lld blocks\n",
                      site ? site : "?", grid.x, grid.y, grid.z,
                      block.x, block.y, block.z, (long long) nblk, (long long) nblk_pad);
    }
    return true;
#else
    GGML_UNUSED(grid);
    GGML_UNUSED(block);
    GGML_UNUSED(site);
    GGML_UNUSED(pad_blocks);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Issue/TODO #42: the shared device-allocation helper (defined in ggml-cuda.cu).  It yields the
// lowest-priority MoE expert-cache arena when an allocation cannot otherwise be satisfied, so every
// device allocation inherits the same fail-soft policy.
cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device);

// GGML_CUDA_DISABLE_FUSION: the master fusion kill-switch (defined in ggml-cuda.cu).  Shared because
// the fusion dispatcher lives in its own TU (ggml-cuda-try-fuse.cu).
bool ggml_cuda_fusion_disabled();

// The per-graph READER COUNTS (TODO #379, defined in ggml-cuda-try-fuse.cuh): one pass over a graph that fills
// every tensor's reader count, so a fusion matcher's whole-graph count is a lookup.
struct ggml_cuda_use_counts;
// The number of node sources that read `t` in `cgraph` -- directly, or through a view (`src->view_src`).  `uc` is
// the node loop's per-graph index; when it is null (a caller outside the loop) the count walks the graph.
// GGML_CUDA_USE_COUNT_INDEX=0 selects the walk, =2 runs both and aborts on a different answer (the oracle).
int ggml_cuda_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_cuda_use_counts * uc);

#define GGML_CUDA_HC_Q8_CNT 1024
#define GGML_CUDA_HC_DOWN_DONE 1024   // >= n_tokens * (hc_lr/32) of the Q8_0 hc_mix band
#define GGML_CUDA_MOE_GLU_Q8_CNT 4096
#define GGML_CUDA_MOE_RED_CNT 4096
#define GGML_CUDA_GDN_NG_CNT 1024     // >= n_seqs * H of the GDN norm fold (ggml_cuda_gdn_ng_*)

// The GDN output gated norm the next GATED_DELTA_NET launch may produce (ggml_cuda_gdn_ng_arm, try-fuse at the GDN node;
// taken by the decode kernel launch in gated_delta_net.cu)
struct ggml_cuda_gdn_ng_request {
    const ggml_tensor * gdn  = nullptr;   // the GATED_DELTA_NET node
    const ggml_tensor * rn   = nullptr;   // RMS_NORM(attn view): skipped with its MUL when taken
    const ggml_tensor * z    = nullptr;   // the gate operand
    const ggml_tensor * w    = nullptr;   // the norm weight
    const ggml_tensor * mm   = nullptr;   // the ssm_out matmul, whose Q8_1 input the launch writes
    float               eps  = 0.0f;
    int                 gate_at   = -1;   // the gate UNARY: skipped with its MUL (and the MUL's reshape) when taken
    int                 gate_skip = 0;
};

// r496 (issue #485): the two residency knobs a cuBLAS handle obeys.  Read from the environment when the
// handle is first created in a context, so per-process (both the mtmd clip context and the text context see
// the same value).  Definitions and the measurements behind the defaults are in ggml-cuda.cu:
//   ggml_cuda_cublas_ws_mib()      -- llama.cpp's own `cublasSetWorkspace` buffer, GGML_CUDA_CUBLAS_WS_MIB
//                                     (default 8; 0 = hand rocBLAS no workspace at all)
//   ggml_cuda_rocblas_devmem_mib() -- what ROCBLAS_DEVICE_MEMORY_SIZE was exported as,
//                                     GGML_CUDA_ROCBLAS_DEVMEM_MIB (default 8; 0 = rocBLAS left alone)
int  ggml_cuda_cublas_ws_mib();
long ggml_cuda_rocblas_devmem_mib();

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    // Host-pinned ring for the strided splice H2D (see `ggml_backend_cuda_set_tensor_2d_async`,
    // `stride_tensor == size && n_copies > 1`).  Owned by the context so the events and pinned
    // buffers are torn down with its streams.  A function-local static ring outlived a *temporary*
    // backend's streams -- the loader's `-lm none` async uploader creates its own meta backend and
    // frees it after the load -- so a later decode reuse of a slot recorded by that backend failed
    // `hipEventSynchronize` with `hipErrorUnknown`.
    struct splice_pin_slot {
        void *      buf = nullptr;
        size_t      sz  = 0;
        cudaEvent_t ev  = nullptr;
    };
    std::vector<splice_pin_slot> splice_pin_ring;
    int                          splice_pin_idx = 0;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // GET_ROWS state gathers skipped in the current graph evaluation; the GDN reading them loads the cache rows itself
    std::vector<const ggml_tensor *> gdn_deferred_gathers;
    // the graph loop's GDN gather deferral state, so that a fusion that takes several GET_ROWS nodes
    // (ggml_cuda_get_rows_batch_try_fuse) can ask the same questions for a later node it would take:
    // the per-graph index (ggml_cuda_gdn_gather_index *), its mode, -1 when the deferral is off
    void * gdn_gather_index_cur = nullptr;
    int    gdn_gather_mode_cur  = -1;
    // the graph loop's per-graph reader counts (ggml_cuda_use_counts *), so that a fusion matcher's reader
    // count is a lookup instead of a whole-graph walk; null outside the node loop
    const void * use_counts_cur = nullptr;

#ifdef USE_CUDA_GRAPH
    // Map from (first_node_ptr, token count) to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe), and a separate
    // graph per decode/verify width.
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // Keyed by (first node, token width, weight identity, structural signature); see ggml_cuda_graph_key.
    // Defined in ggml-cuda.cu, which includes graph.cuh: the body needs the complete ggml_cuda_graph.
    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    // Per-graph cache of quantized Q8_1 matmul inputs.
    // The decode mmvq launcher quantizes src1 to Q8_1 before every matmul.
    // Matmuls sharing the same src1 data (e.g. the qkv/z/alpha/beta projections
    // of one layer, or views of the same tensor) quantize it once and reuse the
    // result. Entries are keyed by the view root of src1 (the tensor that owns
    // the data) plus the data pointer and the quantize layout, so strided views
    // never collide and stack-allocated per-expert slices of the mul_mat_id
    // fallback (same tensor address, distinct data) never reuse each other's
    // quantized tokens. The cache is valid only within one graph execution: a
    // tensor is written once and its data is immutable until the next graph.
    // Cleared at graph start; entries are also keyed by the stream they were
    // quantized on, so forked streams never read unsynchronized data.
    struct q8_1_cache_entry {
        const ggml_tensor * src1 = nullptr;
        const void * data = nullptr;
        int stream_no = 0;
        int64_t ne10 = 0;
        int64_t ne11 = 0;
        int64_t ne12 = 0;
        int64_t ne13 = 0;
        int64_t s11 = 0;
        int64_t s12 = 0;
        int64_t s13 = 0;
        size_t offset = 0;
        size_t size   = 0;
    };
    char * q8_1_arena = nullptr;
    size_t q8_1_arena_size = 0;
    std::vector<char *> q8_1_arena_retired;

    // hc_mix_bf16_up_collapse2 Q8_1 epilogue: per-group row counters, one slice per stream (zeroed once, the
    // kernel resets every counter it completes)
    int * hc_q8_cnt = nullptr;
    // Q8_0 hc_mix_down_dots: per (token, v group) row counters, one slice per stream; zeroed ONCE at allocation,
    // for EVERY stream slice, by a synchronous memset (so no stream can ever observe an unzeroed slice, which an
    // async memset on the allocating stream alone could not promise), and the finisher block resets each counter it
    // completes.  Hence no per-call memset launch.
    unsigned int * hc_down_done = nullptr;
    int * moe_glu_q8_cnt = nullptr;
    int * moe_red_cnt = nullptr;
    // The packed FA KV-group bitmap (`flash_attn_mask_to_KV_blocks`) shared by the attention layers of ONE graph
    // evaluation (fattn.cu, GGML_CUDA_FA_KQ_BLOCKS_REUSE -- opt-in, off by default), owned by the context and freed
    // with it (ggml_cuda_fattn_kq_blocks_free).  There is ONE buffer per context, so the guard is "the same
    // evaluation on the same stream": a second evaluation of this context, or another stream inside one
    // evaluation, declines and builds its own copy into the pool as before.  A captured graph bakes the pointer
    // in, so the buffer is never allocated inside a capture (a site that would need that declines instead).
    struct fattn_kq_blocks_state {
        uint64_t            n_eval     = 0;       // graph evaluations started on this context
        uint64_t            calls      = 0;       // producer sites reached (both arms: the census must not be vacuous OFF)
        uint64_t            eval       = 0;       // the evaluation `buf` was last built in (0: none)
        const ggml_tensor * mask       = nullptr;
        const void *        data       = nullptr; // mask->data of the build (a view can move within one tensor)
        int64_t             key[8]     = {};      // the producer's arguments besides the mask, plus ncols1
        cudaStream_t        stream     = nullptr;
        uint32_t *          buf        = nullptr; // allocated on first use (64 KiB)
        uint64_t            built      = 0;       // census (GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1)
        uint64_t            reused     = 0;
        // why a site declined -- one counter each, so an arm can say WHICH branch it took
        uint64_t            fb_noeval  = 0;       // no graph evaluation started on this context yet
        uint64_t            fb_stream  = 0;       // another stream of the same evaluation
        uint64_t            fb_size    = 0;       // the bitmap is larger than the shared buffer
        uint64_t            fb_capture = 0;       // the buffer does not exist and this is a graph capture
        uint64_t            fb_nomem   = 0;       // the 64 KiB buffer could not be allocated
    } fattn_kq;
    // MoE down + weighted reduction fold (ggml_cuda_mwr_fold_mark): armed at the down MUL_MAT_ID for its mmvq launch, which
    // then also writes the reduction; the reduction fusion at (mwr_done_graph, mwr_done_idx) launches nothing.
    const ggml_tensor * mwr_fold_experts = nullptr;
    const ggml_tensor * mwr_fold_weights = nullptr;
    const ggml_tensor * mwr_fold_scale   = nullptr;
    ggml_tensor *       mwr_fold_dst     = nullptr;
    // the down matmul's own weight scale (ggml_get_src_scale(dst, 0)): the graph applies it as a post-pass over the
    // output the fold consumes in-register, so the fold applies it itself (issue #408).  per_expert indexes it through
    // mwr_fold_ids; the per-channel x per-expert form is refused at ARM time.
    const ggml_tensor * mwr_fold_wscale  = nullptr;
    bool                mwr_fold_wscale_per_expert = false;
    const ggml_tensor * mwr_fold_ids     = nullptr;
    int                 mwr_fold_idx     = -1;
    const ggml_cgraph * mwr_fold_graph   = nullptr;
    // The fold's two family decisions, taken by the layer that OWNS the reduction (ggml_cuda_mwr_exact()/_debug(), in
    // moe-weighted-reduction.cu) at ARM time and carried here so the mmvq launcher, in F2, never names a kernel-family
    // symbol (patch-restructure T4, LAYER-MAP.md §5.2).  Valid exactly when `mwr_fold_experts` is the launched node.
    bool                mwr_fold_contract = false;  // the reduction's arithmetic: contract the fold's MUL+ADD or not
    bool                mwr_fold_log      = false;  // the MWR_DEBUG census lines for this fold
    const ggml_cgraph * mwr_done_graph   = nullptr;
    int                 mwr_done_idx     = -1;
    // Q norm+rope deferred to its layer's K norm+rope node (one rms_norm_mul_rope_f32_qk_pair launch): the Q chain at
    // qk_pend_i of qk_pend_graph, the K chain at qk_pend_j
    const ggml_cgraph * qk_pend_graph = nullptr;
    int                 qk_pend_i     = -1;
    int                 qk_pend_j     = -1;
    // gemma4's plain V norm between the two chains, folded into the pair's V row write (ggml_cuda_qk_pair_vnorm_ok)
    const ggml_tensor * qk_pend_vnorm = nullptr;
    // (expert slot, 32-row group) counters of the fused MoE gate/up -> Q8_1 publish (mul_mat_vec_q_moe); self-resetting
    int * moe_red_counters() {
        if (moe_red_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &moe_red_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_RED_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(moe_red_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_RED_CNT*sizeof(int), stream()));
        }
        return moe_red_cnt + curr_stream_no*GGML_CUDA_MOE_RED_CNT;
    }

    int * moe_glu_q8_counters() {
        if (moe_glu_q8_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &moe_glu_q8_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_GLU_Q8_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(moe_glu_q8_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_GLU_Q8_CNT*sizeof(int), stream()));
        }
        return moe_glu_q8_cnt + curr_stream_no*GGML_CUDA_MOE_GLU_Q8_CNT;
    }

    int * hc_q8_counters() {
        if (hc_q8_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &hc_q8_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_Q8_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(hc_q8_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_Q8_CNT*sizeof(int), stream()));
        }
        return hc_q8_cnt + curr_stream_no*GGML_CUDA_HC_Q8_CNT;
    }

    // ggml_cuda_gdn_ng_*: per (sequence, head) counters, one slice per stream, zeroed once for every slice by a synchronous
    // memset (as hc_down_done); the finisher resets each counter it completes
    int * gdn_ng_counters() {
        if (gdn_ng_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &gdn_ng_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_GDN_NG_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemset(gdn_ng_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_GDN_NG_CNT*sizeof(int)));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return gdn_ng_cnt + curr_stream_no*GGML_CUDA_GDN_NG_CNT;
    }

    unsigned int * hc_down_done_counters() {
        if (hc_down_done == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &hc_down_done, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_DOWN_DONE*sizeof(unsigned int), device));
            CUDA_CHECK(cudaMemset(hc_down_done, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_DOWN_DONE*sizeof(unsigned int)));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return hc_down_done + curr_stream_no*GGML_CUDA_HC_DOWN_DONE;
    }

    // GLU -> Q8_1 (verify band): ggml_cuda_try_fuse sets these for the GLU node it is about to leave to the regular
    // launcher when the next matmul over its output takes the mmvq path; the GLU launcher then also writes that
    // matmul's Q8_1 activation into the quantize cache.  Reset on every try_fuse call, so they never outlive the node.
    const ggml_tensor * glu_q8_1_node = nullptr;
    // GDN output norm (RMS_NORM + MUL) skipped at its node; the gate -> Q8_1 kernel computes it (ggml_cuda_gdn_norm_gate_*)
    const ggml_tensor * gdn_norm_pending = nullptr;
    int                 gdn_norm_gate_at = -1;   // the gate node that computes it
    // GDN output gated norm produced by the GDN launch (ggml_cuda_gdn_ng_*): the armed request, and once a launch took
    // it, the norm node and the gate node the try-fuse skips
    ggml_cuda_gdn_ng_request gdn_ng_req;
    const ggml_tensor *      gdn_ng_rn        = nullptr;
    int                      gdn_ng_gate_at   = -1;
    int                      gdn_ng_gate_skip = 0;
    int *                    gdn_ng_cnt       = nullptr;
    // census (GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1, logged when the context is freed): [0] SIGMOID and [1] SILU gates
    // the gate -> Q8_1 kernel took with the norm, and [2] SILU gates it would have taken but
    // GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0 declined.  All three are counted AT THE GATE NODE, i.e. where the host walks
    // the graph, so a replayed graph adds nothing.
    uint64_t            gdn_norm_gate_census[3] = {};
    // census (GGML_CUDA_TQ_CENSUS=1, logged when the context is freed): TQ1_0 / TQ2_0 weights, [0] MUL_MAT through the
    // small-batch kernel, [1] MUL_MAT through the MMA kernel, [2] GET_ROWS, [3] decode launches of the vec kernel, [4] the
    // nodes they took on top of the first matmul (fused matmuls and ADDs; GGML_CUDA_TQ_FUSE=0: none).  Host-side calls: a replayed graph
    // adds nothing.
    uint64_t            tq_census[5] = {};
    // census (GGML_CUDA_MOE_KQ_CENSUS=1, logged when the context is freed): the routed-expert k-quant GEMMs.  The int8 kernel
    // (mmq-moe-kq.cu), per routed-compact MMQ launch of a Q4_K / Q5_K / Q6_K expert matrix: [0] taken (with
    // GGML_CUDA_MOE_KQ_GEMM_CHECK=1: run as a check after MMQ), left to MMQ because [1] J != 32, [2] the activations are Q4,
    // [3] the expert source is in place, [4] another reason (Q6_K -- this kernel's Q6_K variant measured 2.3x slower than MMQ and
    // always declines -- not RDNA4, several samples, a CUDA pass, GGML_CUDA_DISABLE_MOE_KQ_GEMM=1).  The f16 kernel
    // (mmq-moe-kq-f16.cu, default ON since r494, `GGML_CUDA_MOE_KQ_F16=0` disables), per MUL_MAT_ID or gate / up
    // pair: [5] taken, [6] declined (type, shape, expert count, a fusion, not RDNA4), [7] taken as the fused
    // {gate, up, SwiGLU} triple (GGML_CUDA_MOE_KQ_F16_GLU=0 turns that fusion off; the counter proves it ran, because
    // a bit-identical fusion is invisible to a text arm).  Host-side calls: a replayed graph adds nothing.
    uint64_t            moe_kq_census[8] = {};
    const ggml_tensor * glu_q8_1_mm   = nullptr;
    std::vector<q8_1_cache_entry> q8_1_cache;
    size_t q8_1_arena_pos = 0;

    void q8_1_cache_clear() {
        q8_1_cache.clear();
        q8_1_arena_pos = 0;
    }

    // Returns the cached buffer for (src1, stream_no, layout) if present,
    // otherwise allocates a new one from the arena and records it. The buffer
    // is valid until the next q8_1_cache_clear().
    // Canonical row layout of a (ne11, ne12, ne13) x (s11, s12, s13) activation: size-1 dims dropped, a dim merged
    // into the previous one when it continues it contiguously; out = (n, s) pairs, padded with (1, 0).
    static void q8_1_rows_canon(int64_t ne11, int64_t ne12, int64_t ne13, int64_t s11, int64_t s12, int64_t s13, int64_t out[6]) {
        const int64_t ne[3] = { ne11, ne12, ne13 };
        const int64_t st[3] = { s11, s12, s13 };
        int k = 0;
        for (int i = 0; i < 3; i++) {
            if (ne[i] == 1) {
                continue;
            }
            if (k > 0 && st[i] == out[2*(k - 1)]*out[2*(k - 1) + 1]) {
                out[2*(k - 1)] *= ne[i];
                continue;
            }
            out[2*k] = ne[i];
            out[2*k + 1] = st[i];
            k++;
        }
        for (; k < 3; k++) {
            out[2*k] = 1;
            out[2*k + 1] = 0;
        }
    }

    void * q8_1_cache_get(const ggml_tensor * src1, int stream_no, size_t size,
                          int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
                          int64_t s11, int64_t s12, int64_t s13, bool & found) {
        // Match on the row layout rather than the raw shape: the quantized buffer holds the rows in (i13, i12, i11)
        // order, so two descriptions with the same canonical rows (size-1 dims dropped, contiguous dims merged) are
        // byte-identical -- e.g. the MUL_MAT_ID view [K, 1, n] and the MUL_MAT view [K, n] of one activation.
        // GGML_CUDA_Q8_1_CACHE_EXACT=1 restores the exact-shape match (A/B).
        static const bool exact = getenv("GGML_CUDA_Q8_1_CACHE_EXACT") != nullptr;
        int64_t c[6];
        q8_1_rows_canon(ne11, ne12, ne13, s11, s12, s13, c);
        for (const auto & e : q8_1_cache) {
            if (e.src1 != src1 || e.data != src1->data || e.stream_no != stream_no || e.ne10 != ne10) {
                continue;
            }
            bool same;
            if (exact) {
                same = e.ne11 == ne11 && e.ne12 == ne12 && e.ne13 == ne13 && e.s11 == s11 && e.s12 == s12 && e.s13 == s13;
            } else {
                int64_t ce[6];
                q8_1_rows_canon(e.ne11, e.ne12, e.ne13, e.s11, e.s12, e.s13, ce);
                same = memcmp(c, ce, sizeof(c)) == 0;
            }
            if (same) {
                found = true;
                return q8_1_arena + e.offset;
            }
        }
        found = false;
        if (q8_1_arena_pos + size > q8_1_arena_size) {
            const size_t new_size = std::max(size_t(1) << 25, 2*(q8_1_arena_pos + size)); // 32 MiB min
            char * new_arena = nullptr;
            // Issue/TODO #42: go through the shared helper, not a bare cudaMalloc -- it yields the
            // lowest-priority MoE expert-cache arena on OOM instead of aborting the run (measured: this
            // exact allocation was the one that failed when the arena held the last free VRAM).
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &new_arena, new_size, device));
            if (q8_1_arena != nullptr) {
                CUDA_CHECK(cudaMemcpy(new_arena, q8_1_arena, q8_1_arena_pos, cudaMemcpyDeviceToDevice));
                // Captured CUDA/HIP graphs keep pointers into the old arena, and the multi-token graph that
                // grows it is never captured, so the next decode replay would write to freed memory (page fault
                // in quantize_q8_1 under -sm tensor -ub 2048).  Keep it until the context is destroyed.
                // GGML_CUDA_Q8_1_ARENA_FREE_OLD=1 restores the immediate free (A/B / bisect only).
                static const bool free_old = getenv("GGML_CUDA_Q8_1_ARENA_FREE_OLD") != nullptr;
                if (free_old) {
                    CUDA_CHECK(cudaFree(q8_1_arena));
                } else {
                    q8_1_arena_retired.push_back(q8_1_arena);
                }
            }
            q8_1_arena = new_arena;
            q8_1_arena_size = new_size;
        }
        void * data = q8_1_arena + q8_1_arena_pos;
        q8_1_cache.push_back({ src1, src1->data, stream_no, ne10, ne11, ne12, ne13, s11, s12, s13, q8_1_arena_pos, size });
        q8_1_arena_pos += size;
        return data;
    }

    // Stale-source-pointer guard for the on-the-fly Q8_1 quantize / fused-write launches: the
    // source read range (the tensor's own ne/nb extent) must lie within the root tensor's
    // buffer allocation.  A compute buffer that is reallocated while a cache entry still
    // matches keeps the stored identity true but leaves the source pointer stale; without
    // this the kernel faults (MEMORY_APERTURE_VIOLATION) or silently reads reused memory.
    // Log the layout and return false so the caller aborts.  A pointer fully outside the
    // buffer is not this fault class (some buffer types keep the data elsewhere): let it run.
    static bool q8_1_src_range_ok(const ggml_tensor * src, const void * src_d) {
        if (src == nullptr || src_d == nullptr) {
            return true;
        }
        const ggml_tensor * root = src;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (root->buffer == nullptr) {
            return true;
        }
        const char * base  = reinterpret_cast<const char *>(ggml_backend_buffer_get_base(root->buffer));
        const size_t  bsize = ggml_backend_buffer_get_size(root->buffer);
        if (base == nullptr || bsize == 0) {
            return true;
        }
        const char * p = reinterpret_cast<const char *>(src_d);
        if (p < base || p >= base + bsize) {
            return true;
        }
        if (src->ne[0] <= 0 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->ne[3] <= 0) {
            return true;
        }
        const size_t bytes = (size_t) src->ne[0] * ggml_element_size(src) +
                             (size_t) ((src->ne[1] - 1) * src->nb[1] +
                                       (src->ne[2] - 1) * src->nb[2] +
                                       (src->ne[3] - 1) * src->nb[3]);
        if (p + bytes > base + bsize) {
            GGML_LOG_ERROR("%s: q8_1 source out of range (stale pointer?): tensor '%s' data=%p, root '%s' "
                         "data=%p, buffer=[%p, %p), bytes=%zu, ne=(%lld, %lld, %lld, %lld), "
                         "nb=(%llu, %llu, %llu, %llu)\n",
                         __func__, src->name, (const void *) src_d, root->name, (const void *) root->data,
                         (const void *) base, (const void *) (base + bsize), bytes,
                         (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3],
                         (unsigned long long) src->nb[0], (unsigned long long) src->nb[1], (unsigned long long) src->nb[2],
                         (unsigned long long) src->nb[3]);
            return false;
        }
        return true;
    }

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;

    // Issue #30 TODO 21: F16 staging scratch for a native-capable (q8_0/q4_0/bf16) K/V operand at
    // prefill.  A prefill stages (the conversion is amortised over many query rows, and the F16
    // tiles then feed the cp_async pipeline) while decode/verify reads the raw cache, so this
    // buffer is only ever touched by a multi-token graph -- which is never CUDA-graph captured (see
    // the prefill skip in ggml_backend_cuda_graph_compute).  It is therefore safe to allocate it
    // here instead of reserving it in the compute graph, where the reserve sizes it for n_ctx (up
    // to ~800 MiB per GPU at a 200k context) even though the real scratch tracks the prefix length.
    // One arena per stream (concurrent streams can be staging at the same time), bounding the
    // retained memory to ~1.25x the largest request: the generic pool retains every distinct size,
    // and this request grows with the prefix, so a long prefill would leave ~150 buffers cached.
    // The growth policy is not a performance lever (exact-fit realloc measured the same).
    char * fattn_stage[GGML_CUDA_MAX_STREAMS]      = {};
    size_t fattn_stage_size[GGML_CUDA_MAX_STREAMS] = {};
    // wip/slab-transient-absorption: the arena is served from the slab's wide-phase auxiliary region when
    // the slab is live, so it must not be cudaFree'd and its pointer is only valid for `_gen`.
    bool   fattn_stage_slab[GGML_CUDA_MAX_STREAMS]     = {};
    size_t fattn_stage_slab_gen[GGML_CUDA_MAX_STREAMS] = {};
    bool   fattn_stage_oom_warned                  = false;

    // Total bytes currently held by the per-stream FA prefill staging arenas that live OUTSIDE the slab.
    // Those are a raw device allocation outside the compute-graph reserve, so llama_get_memory_breakdown
    // (and therefore --fit) cannot see them; this accessor is what the accounting hook reports.  A
    // slab-backed arena (wip/slab-transient-absorption) is part of the work region the scheduler already
    // reports, so counting it here would double-count it.
    // Set while this context's stream is inside a graph capture (r326).  A capture cannot grow the FA
    // staging arena below: `cudaMalloc`/`cudaFree` are illegal inside one (on CUDA they return
    // cudaErrorStreamCaptureUnsupported; HIP's relaxed capture mode lets them through, which is what
    // r326 measured, but relying on that would make the same code path behave differently per runtime).
    // Since `GGML_CUDA_GRAPH_MAX_TOKENS` (default 16) a 9..16-row FA op can be captured, and above the
    // <= 8-row band such an op STAGES, so it must not try to grow the arena from inside a capture: it
    // reads the K/V cache natively for that call instead -- the same arithmetic and the same tokens,
    // just without the once-per-ubatch F16 copy.
    bool capturing = false;
    // How many FA stage requests arrived while `capturing` (r326).  The first one logs a line, so a gate can
    // tell "9..16-row staged prefill ran inside a capture" from "it never did" instead of inferring it.
    size_t fattn_stage_capture_calls = 0;

    size_t fattn_stage_bytes() const {
        size_t total = 0;
        for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
            if (fattn_stage_slab[i]) {
                continue;
            }
            total += fattn_stage_size[i];
        }
        return total;
    }

    // Try to make the per-stream staging arena hold at least `size` bytes.  Returns the arena
    // (possibly larger than requested) on success, or nullptr when the device has no room for the
    // transient: the previous arena is kept so a later, smaller request can still be served.
    //
    // A nullptr must not abort the compute: the arena is a deep-prefill *speed* buffer, not a
    // correctness requirement (the caller falls back to reading the raw K/V cache, which is what
    // decode/verify does anyway).  The allocation is deliberately not part of the compute-graph
    // reserve -- the reserve sizes it for n_ctx -- so a llama-server --fit run can legitimately have
    // less free memory at the first deep prefill than the fit projected; failing here must degrade
    // to the native read, not kill the run.
    //
    // `size_hint`, when non-zero, is the eventual full size this arena will be asked for (the F16
    // size of the K/V view roots, capped per operand by GGML_CUDA_FA_STAGE_MAX_MB; computed by
    // launch_fattn).  It is a ceiling on the growth, not a target: a growth aims for at most 4x the
    // request that just arrived, so a shallow prompt does not commit the whole arena while a deep one
    // still reaches the hint in a few steps -- on Windows/WDDM a freed allocation stays committed
    // against the process, so the ladder must not climb 1.25x all the way (that strands roughly 5x
    // the final arena over a deep prefill) and it must not jump to the hint on the first tiny
    // request either (issue #237: 1 GiB per context on a 262144-token cache).  The hint is only
    // honoured when it stays within the optional-allocation free cap (the slab-active guard), and
    // the plain growth step still runs if it is refused or its cudaMalloc fails -- an oversized (or
    // unbounded) hint can never cost more than the pre-change path.  GGML_CUDA_FA_STAGE_PREALLOC=0
    // disables the hint (A/B and bisection).
    void * fattn_stage_try_get(int stream_no, size_t size, size_t size_hint = 0) {
        GGML_ASSERT(stream_no >= 0 && stream_no < GGML_CUDA_MAX_STREAMS);
        // wip/slab-transient-absorption: a slab-backed arena is only valid for the wide-phase generation
        // it was allocated in.  The region is released (and the generation bumped) at the prefill ->
        // decode transition, after which the arena may own those bytes.
        if (fattn_stage_slab[stream_no] &&
            fattn_stage_slab_gen[stream_no] != ggml_cuda_slab_wide_aux_gen(device)) {
            fattn_stage[stream_no]          = nullptr;
            fattn_stage_size[stream_no]     = 0;
            fattn_stage_slab[stream_no]     = false;
            fattn_stage_slab_gen[stream_no] = 0;
        }
        if (capturing && fattn_stage_capture_calls++ == 0) {
            GGML_LOG_WARN("%s: dev=%d: a staged FA op is running inside a graph capture (a 9..16-token graph "
                          "with a native-capable K/V cache); the staging arena is not grown from inside a "
                          "capture, so this call reads the K/V cache natively\n", __func__, device);
        }
        if (size > fattn_stage_size[stream_no]) {
            if (capturing) {
                // A capture cannot grow this arena (see `capturing` above).  Return nullptr so the caller
                // takes the native K/V read for this op; do NOT latch the OOM warning -- free VRAM was
                // never the reason, and the message would be a lie in every later report.
                return nullptr;
            }
            // 0 = the plain 1.25x ladder (pre-r53), 1 = the r156 ceiling (a growth aims for at most
            // 4x the request, the default), 2 = EAGER: allocate the hint in one go at the first request
            // (the r149 behaviour, and the opt-in answer for Windows/WDDM, where a freed allocation stays
            // committed and a late step lands in shared memory -- issue #138 / the issue #237 follow-up).
            // Opt-in on purpose: eager costs the full peak even when the memory is available, so the
            // default stays one policy everywhere instead of a platform-dependent matrix.
            static const int prealloc_mode = []() {
                const char * e = getenv("GGML_CUDA_FA_STAGE_PREALLOC");
                return e != nullptr ? atoi(e) : 1;
            }();
            const size_t cached    = fattn_stage_size[stream_no];
            const size_t new_size  = std::max<size_t>(size_t(1) << 24, size + size/4); // 16 MiB floor, 25% growth
            // Issue #237: the hint is the *eventual* full size, and it is a CEILING, not a target.  The
            // first FA call of a large-context prefill asks for almost nothing (2 MiB at -ub 512 on a
            // 262144-token cache), so honouring the hint unconditionally commits the whole arena on the
            // first prefill ubatch: 1 GiB per context at the 512 MiB per-operand cap.  Until r125 only the
            // target context reached this; since the draft KV follows -ctk the MTP draft context stages
            // too, so a q8_0-KV config held 1 GiB more than the f16 draft KV it saved (issue #237).  So a
            // growth aims for at most 4x the request that just arrived, never above the hint: a short
            // prompt stays at the 16 MiB floor and a deep one climbs to the hint in <= 3 steps, which
            // bounds the WDDM ladder stranding of issue #138 to ~1/3 of the final arena instead of 5x.
            const size_t hint_step = size_hint < size ? 0 :
                prealloc_mode >= 2 ? size_hint :
                prealloc_mode == 1 ? std::max<size_t>(size_t(1) << 24,
                      std::min(size_hint, size > SIZE_MAX/4 ? SIZE_MAX : 4*size)) : 0;
            const size_t want      = std::max(new_size, hint_step);
            // Outside bytes only: a slab-backed stream already reports through the work region.
            const size_t cur_total = fattn_stage_bytes() -
                (fattn_stage_slab[stream_no] ? 0 : fattn_stage_size[stream_no]);
            size_t alloc_size = want;
            char * new_arena = nullptr;
            const auto log_stage = [&](size_t alloc, bool slab) {
                if (!ggml_cuda_slab_stats_on()) {
                    return;
                }
                GGML_LOG_WARN("FA_STAGE dev=%d stream=%d request=%.1f MiB cached=%.1f MiB alloc=%.1f MiB slab=%d\n",
                    device, stream_no, (double) size/1048576.0, (double) cached/1048576.0,
                    (double) alloc/1048576.0, (int) slab);
            };
            // wip/slab-transient-absorption: the FA staging arena is a WIDE-PHASE transient, so give it a
            // home in the slab's wide auxiliary region first.  That keeps it out of the headroom budget
            // (~762 MiB on the field GSQ config, more on a wide-ubatch config) and returns its bytes to
            // the arena on the prefill -> decode transition, exactly like the ring and the wide view.
            if (ggml_cuda_slab_active(device)) {
                size_t gen = 0;
                void * p = ggml_cuda_slab_wide_aux_alloc(device, want, &gen);
                if (p != nullptr) {
                    if (fattn_stage[stream_no] != nullptr && !fattn_stage_slab[stream_no]) {
                        ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old arena
                        CUDA_CHECK(cudaFree(fattn_stage[stream_no]));
                    }
                    fattn_stage[stream_no]          = (char *) p;
                    fattn_stage_size[stream_no]     = want;
                    fattn_stage_slab[stream_no]     = true;
                    fattn_stage_slab_gen[stream_no] = gen;
                    log_stage(want, true);
                    return p;
                }
                // Fall through: a wide verify below the ring's arming gate (9..16 rows) or a prefill that
                // ran before the narrow floor existed.  The raw allocation stays bounded by the G4 cap.
            }
            if (want > new_size) {
                if (optional_alloc_within_free_cap(cur_total + want)) {
                    if (cudaMalloc(&new_arena, want) == cudaSuccess) {
                        alloc_size = want;
                    } else {
                        (void) cudaGetLastError(); // clear the sticky error, fall back to the growth step
                    }
                }
            }
            if (new_arena == nullptr) {
                alloc_size = new_size;
                // fit-slab-accounting revival (G4): bound this optional transient by the free VRAM it would
                // still leave when the movable-boundary slab is active (see
                // `optional_alloc_within_free_cap`).  A refusal falls back to the native K/V read.
                if (!optional_alloc_within_free_cap(cur_total + new_size)) {
                    if (!fattn_stage_oom_warned) {
                        fattn_stage_oom_warned = true;
                        GGML_LOG_WARN("%s: leaving the FA prefill staging arena at %zu MiB rather than %zu MiB "
                                      "(the slab is active and free VRAM is tight); reading the K/V cache "
                                      "natively instead (prefill may be slower)\n",
                                      __func__, fattn_stage_size[stream_no] >> 20, new_size >> 20);
                    }
                    return nullptr;
                }
                if (cudaMalloc(&new_arena, new_size) != cudaSuccess) {
                    (void) cudaGetLastError(); // clear the sticky error
                    if (!fattn_stage_oom_warned) {
                        fattn_stage_oom_warned = true;
                        GGML_LOG_WARN("%s: not enough free device memory for a %zu MiB FA prefill staging "
                                      "buffer, reading the K/V cache natively instead (prefill may be slower)\n",
                                      __func__, new_size >> 20);
                    }
                    return nullptr;
                }
            }
            if (fattn_stage[stream_no] != nullptr) {
                if (!fattn_stage_slab[stream_no]) {
                    ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old arena
                    CUDA_CHECK(cudaFree(fattn_stage[stream_no]));
                }
                fattn_stage_slab[stream_no]     = false;
                fattn_stage_slab_gen[stream_no] = 0;
            }
            fattn_stage[stream_no]      = new_arena;
            fattn_stage_size[stream_no] = alloc_size;
            log_stage(alloc_size, false);
        }
        return fattn_stage[stream_no];
    }

    // Op-offload H2D staging transport (issue #50 WIP).  Whole-tensor host->device uploads of offloaded
    // weights are issued on a dedicated copy stream (stream 1) into a small ring of device slots, so
    // the upload of one split overlaps the compute of the previous one.  stage_buffer grows a slot on
    // demand and returns null on allocation failure (the caller then falls back to the in-order path).
    static constexpr int H2D_STAGE_SLOTS = 16;
    void * h2d_stage[H2D_STAGE_SLOTS]      = {};
    size_t h2d_stage_size[H2D_STAGE_SLOTS] = {};
    // wip/slab-ring-region: this slot was carved from the slab's reserved stage region (do not cudaFree it;
    // the slab owns the VA, and it is handed to the arena when the ring is disarmed).
    bool   h2d_stage_slab[H2D_STAGE_SLOTS] = {};
    size_t h2d_stage_total                 = 0;
    size_t h2d_stage_max_req               = 0;

    // Bytes the ring currently holds (for llama_get_memory_breakdown / --fit diagnostics).
    size_t h2d_stage_bytes() const {
        return h2d_stage_total;
    }

    // Worst-case bytes the transport region can grow to for a model whose largest host-resident weight
    // tensor is `max_table` bytes, capped by the region's own CAP (`ggml_cuda_h2d_stage_cap_bytes`): the region
    // cannot exceed it, and `max_table` can be a 27 GiB MERGED host tensor, so the uncapped bound would be a
    // number nothing could ever allocate.  Used by the --fit / no-alloc bound -- the region lives outside the
    // compute-graph reserve -- so this keeps the --fit term, the region request and the buffers in agreement.
    static size_t h2d_stage_bound(size_t max_table) {
        if (max_table == 0) {
            return 0;
        }
        const size_t bound = (size_t) h2d_stage_slots() * (max_table + 512);
        const size_t cap   = ggml_cuda_h2d_stage_cap_bytes();
        return cap > 0 && bound > cap ? cap : bound;
    }

    // wip/slab-ring-region: bytes the slab should reserve for the transport region.  The auto budget is the same
    // `h2d_stage_bound`; GGML_SCHED_STAGE_MAX_MB bounds it explicitly; 0 when staging is disabled.  The slab
    // carves it as a fixed, non-evictable region and hands it back to the arena when it is disarmed.
    static size_t h2d_stage_region_bytes(size_t max_table) {
        if (max_table == 0) {
            return 0;
        }
        // read once (this runs per slab/reserve query); getenv() is expensive on Windows
        static const int stage_env = [] {
            const char * e = getenv("GGML_SCHED_STAGE");
            return e != nullptr ? atoi(e) : -1;
        }();
        if (stage_env == 0) {
            return 0;
        }
        size_t bound = h2d_stage_bound(max_table);
        // `max_table` comes from `llama_model::max_host_weight_tensor_bytes()`, which can be a MERGED host
        // tensor (every layer/expert in one) far larger than one staged table -- measured 27 GiB on
        // Qwen3.8-Flash-Next where the largest staged slice is 270 MiB.  Cap the auto hole so it stays
        // proportional to a real table (the context's VRAM/4 cap); a staged request larger than a slot falls back
        // to cudaMalloc, the pre-change path.  An explicit `GGML_SCHED_STAGE_MAX_MB` still wins; 6144 MiB is the
        // fallback for a consumer that never auto-sizes.
        const size_t cap = ggml_cuda_h2d_stage_cap_bytes();
        if (bound > cap) {
            bound = cap;
        }
        const size_t explicit_budget = h2d_stage_budget_explicit();
        if (explicit_budget > 0 && explicit_budget < bound) {
            bound = explicit_budget;
        }
        return bound;
    }

    // The STAGE depth: how many buffer-sized slots this backend keeps.  It is the transport PIPELINE's buffer
    // count (`ggml_backend_cuda_transport_bufs`), read at USE time: the decision lands after the scheduler and the
    // slab exist, so a cached copy would be the old one.
    static int h2d_stage_slots() {
        // wip/flash-next-prefill: the ONE process-wide count (`ggml_backend_cuda_transport_bufs`) -- the
        // scheduler's pipeline depth, this backend's stage array and the slab's transport region follow the SAME
        // number, and it is decided LATE from the expert cache's settled arena (the residency rule in
        // `ggml_cuda_moe_transport_decide`) instead of from free VRAM at startup.  `GGML_SCHED_PIPELINE_BUFS`
        // still wins.
        const int n = ggml_backend_cuda_transport_bufs();
        return n < 1 ? 1 : (n > H2D_STAGE_SLOTS ? H2D_STAGE_SLOTS : n);
    }

    // Explicit budget from GGML_SCHED_STAGE_MAX_MB (MiB), or 0 when unset (auto-sized).
    static size_t h2d_stage_budget_explicit() {
        static const size_t budget = []() {
            const char * e = getenv("GGML_SCHED_STAGE_MAX_MB");
            const long mb = e ? atol(e) : 0;
            return mb > 0 ? (size_t) mb * 1024 * 1024 : (size_t) 0;
        }();
        return budget;
    }

    // fit-slab-accounting revival (G4, issue #117): optional raw device allocations -- the op-offload
    // H2D staging transport and the FA prefill staging arena -- live OUTSIDE both the compute-graph reserve
    // and the movable-boundary slab.  When the slab is active, the VRAM outside it (the slab's
    // GGML_CUDA_SLAB_HEADROOM_MIB) is the only source for the consumers it cannot route: hipBLASLt's
    // Tensile code objects + workspace, and the MTP draft buffer.  An unbounded optional transient can
    // consume that reserve, after which the next `ggml_cuda_device_malloc` cannot be satisfied -- the
    // arena's physical is mapped INTO the slab and ROCm will not unmap a sub-range, so the arena cannot
    // yield it back -- and the run aborts (`exit 134`) or, on a thin headroom, corrupts silently.
    // Bound every optional transient to `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT`% of the currently-free
    // VRAM (default 50, 0 disables).  A refusal is fail-soft: the caller falls back (serial staging /
    // native K/V read).  Inert when the slab is inactive (no headroom policy to protect).
    static int optional_alloc_max_free_pct() {
        static const int n = []() {
            const char * e = getenv("GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT");
            int v = e ? atoi(e) : 50;
            if (v < 0)   v = 0;
            if (v > 100) v = 100;
            return v;
        }();
        return n;
    }

    // Returns true when growing an optional allocation to a total of `new_total` bytes stays within the
    // cap above.  Slab-inactive devices and a 0 cap always allow (the pre-slab behaviour); a failed
    // measurement also allows (fail-soft, never invert a working run into a refuse on a driver hiccup).
    bool optional_alloc_within_free_cap(size_t new_total) const {
        if (!ggml_cuda_slab_active(device)) {
            return true;
        }
        const int pct = optional_alloc_max_free_pct();
        if (pct <= 0) {
            return true;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return true;
        }
        if (new_total <= free_b / 100 * (size_t) pct) {
            return true;
        }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("optional device allocation refused: %.0f MiB total against %.0f MiB free "
                          "(the movable-boundary slab is active; the cap is %d%%).  The caller falls "
                          "back.  Raise GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT to allow.\n",
                          (double) new_total / (1024 * 1024), (double) free_b / (1024 * 1024), pct);
        }
        return false;
    }

    // Total device budget for the staging ring.  GGML_SCHED_STAGE_MAX_MB (MiB) bounds it explicitly
    // (A/B and VRAM control).  When it is unset the budget is **auto-sized so the full ring can hold
    // the largest upload seen**: the old fixed 2048 MiB default held only four 450 MiB expert tables,
    // so the fifth growth tripped the budget and the scheduler disabled staging for the rest of the run
    // (issue #93: qwen4exp `-ncmoe`, whose tables are 450 MiB, silently lost the ring).  A growth past
    // the budget returns null and the scheduler falls back; a failed cudaMalloc is still handled, so
    // this cannot turn a load into an OOM the explicit path would have avoided.
    size_t h2d_stage_budget(size_t new_size) {
        const size_t explicit_budget = h2d_stage_budget_explicit();
        if (explicit_budget > 0) {
            return explicit_budget;
        }
        size_t max_slot = new_size;
        for (int s = 0; s < H2D_STAGE_SLOTS; ++s) {
            if (h2d_stage_size[s] > max_slot) {
                max_slot = h2d_stage_size[s];
            }
        }
        return (size_t) h2d_stage_slots() * (max_slot + 512);
    }

    // wip/slab-transient-absorption (F5, step 0): once the movable-boundary slab is live for a host-expert
    // model, a staging shortfall is a REFUSAL, not a raw cudaMalloc.  The outside pool is the slab headroom
    // (measured ~0.3-0.6 GiB free at steady state), an order of magnitude smaller than the region that just
    // failed; a growth there either fails (and the caller takes the serial path anyway) or eats the reserve
    // FA staging / hipBLASLt / the pool need -- the abort-or-silently-corrupt mode the slab exists to
    // prevent.  It also left a block OUTSIDE the slab that the transport could never give back (a slot only
    // migrates on a later growth).  `GGML_CUDA_SLAB_TRANSPORT_FALLBACK=1` restores the cudaMalloc fallback for
    // A/B and bisection; `GGML_SCHED_STAGE=0` disables staging entirely (pre-slab).
    static bool h2d_stage_slab_fallback() {
        static const bool on = [] {
            const char * e = getenv("GGML_CUDA_SLAB_TRANSPORT_FALLBACK");
            if (e == nullptr) {
                e = getenv("GGML_CUDA_SLAB_STAGE_FALLBACK");   // alias (the earlier spelling)
            }
            return e != nullptr && atoi(e) != 0;
        }();
        return on;
    }

    // wip/flash-next-prefill: drop a slot's memory back to wherever it came from.  Called by the scheduler when a
    // graph carries no host-weight staging at all (decode-only), i.e. at the prefill -> decode transition, so the
    // pipeline's buffers stop holding the slab's work band and the arena can take it.
    //
    // A slab-served slot lives INSIDE the transport region, i.e. in the work band, which `arena_free` cannot
    // reclaim (it only serves the arena's own range) -- the region's bump cursor is what makes the space reusable,
    // so the LAST release hands it back (`ggml_cuda_slab_transport_reset`).  Without that a server's second
    // prefill would find the region exhausted and silently stream from the host.
    void h2d_stage_release(int slot) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (h2d_stage[slot] == nullptr) {
            return;
        }
        if (!h2d_stage_slab[slot]) {
            ggml_cuda_graph_mem_freed(device);
            CUDA_CHECK(cudaFree(h2d_stage[slot]));
        }
        h2d_stage_total -= h2d_stage_size[slot];
        h2d_stage[slot]          = nullptr;
        h2d_stage_size[slot]     = 0;
        h2d_stage_slab[slot]     = false;
        if (h2d_stage_total == 0) {
            ggml_cuda_slab_transport_reset(device);
        }
    }

    void * h2d_stage_buffer(int slot, size_t size) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (size > h2d_stage_size[slot]) {
            const size_t old_size = h2d_stage_size[slot];
            const size_t new_size = size + 512;
            if (new_size > h2d_stage_max_req) {
                h2d_stage_max_req = new_size;
            }
            if (h2d_stage_total - old_size + new_size > h2d_stage_budget(new_size)) {
                return nullptr;
            }
            // wip/slab-ring-region: serve the slot from the slab's reserved, non-evictable stage region first.
            // The slot is allocated ONCE at the full per-slot capacity, so its VA is stable for the life of
            // the slab (a growing layout does not free/realloc it, so no captured graph is invalidated) and
            // it does not draw on the free VRAM the G4 cap protects.
            if (!h2d_stage_slab[slot]) {
                const size_t cap = ggml_cuda_slab_stage_slot_capacity(device);
                // issue #164: when the ring is armed, serve the slot at its real size (bump-allocated, so
                // its VA is still stable) rather than only when it fits the even per-slot capacity.  A
                // model whose largest staged slice exceeds `stage_region / slots` would otherwise fall
                // back to cudaMalloc even though the region has room.  The region bound is enforced in
                // `ggml_cuda_slab_arena_alloc_transient`.
                if (cap > 0) {
                    const size_t want = cap >= new_size ? cap : new_size;
                    void * p = ggml_cuda_slab_arena_alloc_transient(device, want);
                    if (p != nullptr) {
                        // F5 defect 2: a slot that MIGRATES into the slab must release the raw block it
                        // held.  The slab branch used to return before the cudaFree below, so the old block
                        // was neither freed nor counted (h2d_stage_total still subtracted `old_size`).
                        if (h2d_stage[slot] != nullptr) {
                            ggml_cuda_graph_mem_freed(device);
                            CUDA_CHECK(cudaFree(h2d_stage[slot]));
                        }
                        h2d_stage[slot]      = p;
                        h2d_stage_size[slot] = want;
                        h2d_stage_total     += want - old_size;
                        h2d_stage_slab[slot] = true;
                        return p;
                    }
                }
            }
            // wip/slab-transient-absorption (F5, step 0): slab-only.  A shortfall is a refusal here, so the
            // scheduler takes its non-staged path (see `h2d_stage_slab_fallback`).  TWO causes, and the message
            // has to tell them apart because only one is worth acting on:
            //   * the transport region is not carved NOW (it is carved by the wide compute view's placement and
            //     released at every prefill -> decode transition) -- the selector is supposed to gather in that
            //     state, so reaching this line means a path that did not ask (an A/B arm, a Meta split);
            //   * a buffer is genuinely wider than the region's per-slot capacity (`region / depth`), i.e. the
            //     carved region and the pipeline's depth disagree -- `GGML_SCHED_PIPELINE_BUFS` is the depth.
            if (ggml_cuda_slab_active(device) && ggml_cuda_slab_stage_requested() && !h2d_stage_slab_fallback()) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    const size_t cap  = ggml_cuda_slab_stage_slot_capacity(device);
                    const size_t reg  = ggml_cuda_slab_stage_region(device);
                    if (reg == 0) {
                        GGML_LOG_WARN("%s: device %d: no transport region is carved for this pass, so a %zu MiB "
                                      "pipeline buffer cannot be staged and the split takes the serial whole-table "
                                      "upload.  The region is carved when the wide compute view is placed (and is "
                                      "released at every prefill -> decode transition), so this pass is the one "
                                      "before that placement.\n",
                                      __func__, device, new_size >> 20);
                    } else {
                        GGML_LOG_WARN("%s: device %d: a %zu MiB pipeline buffer exceeds the transport region's "
                                      "per-slot capacity (%zu MiB = %.1f MiB region / %d buffer(s)), so staging is "
                                      "refused for this pass and the split takes the serial whole-table upload.  "
                                      "The region is one buffer x the pipeline's DEPTH: "
                                      "GGML_SCHED_PIPELINE_BUFS sets the depth (1..3), and a region below "
                                      "depth x the largest split set is what produces this line.  "
                                      "GGML_CUDA_SLAB_TRANSPORT_FALLBACK=1 restores the plain cudaMalloc slot "
                                      "for an A/B.\n",
                                      __func__, device, new_size >> 20, cap >> 20,
                                      (double) reg / 1048576.0,
                                      (int) ggml_backend_cuda_context::h2d_stage_slots());
                    }
                }
                return nullptr;
            }
            // cudaMalloc fallback (slab-inactive devices / the ring deliberately left outside the slab).
            // fit-slab-accounting revival (G4, issue #117): bound the ring by the free VRAM it would still
            // leave.  See `optional_alloc_within_free_cap` above.
            if (!optional_alloc_within_free_cap(h2d_stage_total - old_size + new_size)) {
                return nullptr;
            }
            if (h2d_stage_slab[slot]) {
                // A slab slot cannot hold `new_size` (the hole is sized for `max_table`): drop the slab
                // view and fall through to cudaMalloc.  The hole block is not reclaimable, so it is left
                // unused; this is the GGML_SCHED_STAGE_MAX_MB-smaller-than-the-table case.
                h2d_stage[slot]      = nullptr;
                h2d_stage_size[slot] = 0;
                h2d_stage_slab[slot] = false;
                h2d_stage_total     -= old_size;
            } else if (h2d_stage[slot] != nullptr) {
                ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old slot
                CUDA_CHECK(cudaFree(h2d_stage[slot]));
                h2d_stage[slot]      = nullptr;
                h2d_stage_size[slot] = 0;
            }
            void * p = nullptr;
            if (cudaMalloc(&p, new_size) != cudaSuccess) {
                (void) cudaGetLastError(); // clear the sticky error
                return nullptr;
            }
            h2d_stage[slot]      = p;
            h2d_stage_size[slot] = new_size;
            h2d_stage_total     += new_size - old_size;
        }
        if (h2d_stage_slab[slot]) {
            // wip/slab-ring-region: the stage region is reserved only while the WIDE view is (the boundary is
            // above the narrow floor).  If it is not, this slot's VA belongs to the arena and must not be
            // read; refuse so the scheduler takes the serial fallback.
            if (ggml_cuda_slab_stage_slot_capacity(device) == 0) {
                return nullptr;
            }
        }
        return h2d_stage[slot];
    }

    void h2d_stage_free() {
        for (int s = 0; s < H2D_STAGE_SLOTS; ++s) {
            if (h2d_stage[s] != nullptr) {
                if (!h2d_stage_slab[s]) {
                    CUDA_CHECK(cudaFree(h2d_stage[s]));
                }
                h2d_stage[s]      = nullptr;
                h2d_stage_size[s] = 0;
                h2d_stage_slab[s] = false;
            }
            if (h2d_pin[s] != nullptr) {
                CUDA_CHECK(cudaFreeHost(h2d_pin[s]));
                h2d_pin[s]      = nullptr;
                h2d_pin_size[s] = 0;
            }
            if (h2d_pin_ev[s] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(h2d_pin_ev[s]));
                h2d_pin_ev[s] = nullptr;
            }
        }
        if (h2d_scratch_ptr != nullptr) {
            CUDA_CHECK(cudaFree(h2d_scratch_ptr));
            h2d_scratch_ptr  = nullptr;
            h2d_scratch_size = 0;
        }
        h2d_stage_total = 0;
        ggml_cuda_slab_transport_reset(device);
    }

    // Pinned host staging for a *gathered* upload (wip/tensor-split-expert-split): a split device's
    // slice is strided in the source weight, so it is gathered on the host into a pinned slot and then
    // 1-D H2D'd on the copy stream.  A pageable buffer would make that copy block the host (so it could
    // not be queued); the per-slot event guards reuse until the copy that read it has completed.
    // Pinned host staging for a *gathered* upload (wip/tensor-split-expert-split): a split device's
    // slice is strided in the source weight, so it is gathered on the host into a pinned slot and then
    // 1-D H2D'd on the copy stream.  A pageable buffer would make that copy block the host (so it could
    // not be queued); the per-slot event guards reuse until the copy that read it has completed.
    void * h2d_pin[H2D_STAGE_SLOTS]         = {};
    size_t h2d_pin_size[H2D_STAGE_SLOTS]    = {};
    cudaEvent_t h2d_pin_ev[H2D_STAGE_SLOTS] = {};

    void * h2d_pin_buffer(int slot, size_t size) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (size > h2d_pin_size[slot]) {
            if (h2d_pin[slot] != nullptr) {
                CUDA_CHECK(cudaFreeHost(h2d_pin[slot]));
                h2d_pin[slot]      = nullptr;
                h2d_pin_size[slot] = 0;
            }
            void * p = nullptr;
            if (cudaMallocHost(&p, size) != cudaSuccess) {
                (void) cudaGetLastError(); // clear the sticky error
                return nullptr;
            }
            h2d_pin[slot]      = p;
            h2d_pin_size[slot] = size;
        }
        if (h2d_pin_ev[slot] == nullptr) {
            if (cudaEventCreateWithFlags(&h2d_pin_ev[slot], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
        }
        return h2d_pin[slot];
    }

    // wip/tensor-split-expert-split: one per-device scratch for the *whole range* H2D that a
    // fine-grained split gather stages through.  `ffn_down_exps` splits on the innermost dim, so its
    // device slice is 500k+ blocks of a few hundred bytes (a per-block host gather is hundreds of
    // thousands of `memcpy` calls); instead H2D the contiguous range once and let a device D2D copy do
    // the compaction.  Bounded (256 MiB) so it can never turn a load into an OOM; a range that does not
    // fit falls back to the plain spliced path.
    void * h2d_scratch_ptr  = nullptr;
    size_t h2d_scratch_size = 0;
    void * h2d_scratch(size_t size) {
        if (h2d_scratch_ptr != nullptr && size <= h2d_scratch_size) {
            return h2d_scratch_ptr;
        }
        if (size > 256ull*1024*1024) {
            return nullptr;
        }
        if (h2d_scratch_ptr != nullptr) {
            CUDA_CHECK(cudaFree(h2d_scratch_ptr));
            h2d_scratch_ptr  = nullptr;
            h2d_scratch_size = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, size) != cudaSuccess) {
            (void) cudaGetLastError(); // clear the sticky error
            return nullptr;
        }
        h2d_scratch_ptr  = p;
        h2d_scratch_size = size;
        return h2d_scratch_ptr;
    }

    cudaStream_t copy_stream() { return stream(device, GGML_CUDA_STREAM_COPY_BASE); }

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = (size_t) ggml_cuda_cublas_ws_mib() << 20;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            if (cublas_workspace_sizes[device] != 0) {
                CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
                CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            }
#if defined(GGML_USE_HIP)
            // r496 (issue #485): the per-context residency, printed where it is decided (visible at `-lv 4`).
            GGML_LOG_INFO("ggml_cuda (device %d): cuBLAS residency: workspace %.1f MiB (GGML_CUDA_CUBLAS_WS_MIB), "
                          "rocBLAS device memory %ld MiB (ROCBLAS_DEVICE_MEMORY_SIZE); "
                          "hipBLASLt adds its own ~33 MiB at the first GEMM\n",
                          device, cublas_workspace_sizes[device] / 1048576.0,
                          ggml_cuda_rocblas_devmem_mib());
#endif
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    // The device pool is a STACK: `ggml_cuda_pool_vmm::free` asserts LIFO (and the non-VMM pool silently
    // corrupts its accounting on an out-of-order free).  The per-graph caches below keep their buffers
    // across statements and evict/grow/replace them in an order the pool cannot accept (a cache eviction
    // frees the OLDEST block while newer ones are live).  Every such buffer is therefore registered here
    // at allocation and released through this stack: a kill only MARKS it dead, and it is really freed
    // when it reaches the top.  `release_all` drains whatever is left at the end of a graph, top first.
    //
    // A block that only has to live for the current statement (the hc_combine_norm base copy) must be
    // pushed as the LAST pool allocation of that statement, so its kill really frees it; pushed before a
    // long-lived block it waits under it until the end of the graph, which is how one 84 MiB copy per layer
    // accumulated across a `-sm layer` prefill graph (GitHub issue #290).  `size`/`kind` exist so
    // `pool_stack_census()` can report what a graph retained.
    enum pool_stack_kind { POOL_STACK_MMB = 0, POOL_STACK_BF16, POOL_STACK_HC, POOL_STACK_KIND_COUNT };
    // `obj` is the host-side wrapper the `del` callback destroys; `dev` is the DEVICE buffer inside it, which is
    // what the pool's LIFO is about (the two are different address spaces -- handing the wrapper to the pool would
    // compare a heap pointer against a device VA and defer every release).
    struct pool_stack_entry { void * obj; void * dev; void (*del)(void *); size_t size; unsigned char kind; bool dead; };
    std::vector<pool_stack_entry> pool_stack;
    // Census counter (see pool_stack_census): hc_combine_norm base copies MADE since the previous census, so
    // `hc_live=0` can be told apart from an arm that never makes a copy at all.
    size_t pool_stack_hc_made = 0;

    void pool_stack_push(void * obj, void * dev, void (*del)(void *), size_t size, pool_stack_kind kind) {
        pool_stack.push_back({ obj, dev, del, size, (unsigned char) kind, false });
    }
    void pool_stack_pop_dead() {
        ggml_cuda_pool & p = pool();
        while (!pool_stack.empty() && pool_stack.back().dead) {
            // A kill only frees the block when it is REALLY the pool's newest allocation.  `pool_stack` holds
            // the cached blocks and cannot see the plain `ggml_cuda_pool_alloc` temporaries of every caller, so
            // "top of the stack" is not "top of the pool": the BF16 src1 cache block can be the graph's FIRST
            // allocation (a fused producer fills it at the first statement) while a later `mul_mat_id` holds
            // three plain blocks above it, and the clear at ITS exit would then free offset 0 below them -- the
            // r414 class again, measured on gfx1201 as TODO #444's `pool free OUT OF ORDER` abort.  A block that
            // is not the newest stays dead and is drained (top first) by `pool_stack_release_all` at graph end.
            if (!p.is_newest(pool_stack.back().dev, pool_stack.back().size)) {
                break;
            }
            pool_stack.back().del(pool_stack.back().obj);
            pool_stack.pop_back();
        }
    }
    void pool_stack_kill(void * obj) {
        if (obj == nullptr) {
            return;
        }
        for (size_t i = pool_stack.size(); i-- > 0;) {
            if (pool_stack[i].obj == obj) {
                pool_stack[i].dead = true;
                break;
            }
        }
        pool_stack_pop_dead();
    }
    void pool_stack_release_all() {
        for (size_t i = pool_stack.size(); i-- > 0;) {
            pool_stack[i].del(pool_stack[i].obj);
        }
        pool_stack.clear();
    }
    bool pool_stack_empty() const { return pool_stack.empty(); }

    // Diagnostic (GGML_CUDA_POOL_STACK_CENSUS=1): what this graph still holds on the pool stack when it
    // reaches its end, i.e. before the per-graph caches are yielded.  The per-kind counts are LIVE entries
    // (still keyed and in use); `dead` is the pile of KILLED entries that could not reach the top -- the
    // LIFO-blocked class behind issue #290 -- and `bytes` is what the graph really still holds (live + dead).
    void pool_stack_census() {
        static const bool on = [] {
            const char * e = getenv("GGML_CUDA_POOL_STACK_CENSUS");
            return e != nullptr && atoi(e) != 0;
        }();
        if (!on) {
            return;
        }
        size_t n[POOL_STACK_KIND_COUNT] = {};
        size_t b[POOL_STACK_KIND_COUNT] = {};
        size_t live = 0, dead = 0, bytes = 0, dead_bytes = 0;
        for (const auto & e : pool_stack) {
            bytes += e.size;
            if (e.dead) {
                dead++;
                dead_bytes += e.size;
                continue;
            }
            live++;
            n[e.kind]++;
            b[e.kind] += e.size;
        }
        GGML_LOG_WARN("POOL_STACK_CENSUS dev=%d live=%zu dead=%zu/%.1f bytes=%.1f MiB | "
                      "hc=%zu/%.1f made=%zu mmb=%zu/%.1f bf16=%zu/%.1f\n",
            device, live, dead, (double) dead_bytes / 1048576.0, (double) bytes / 1048576.0,
            n[POOL_STACK_HC], (double) b[POOL_STACK_HC] / 1048576.0, pool_stack_hc_made,
            n[POOL_STACK_MMB], (double) b[POOL_STACK_MMB] / 1048576.0,
            n[POOL_STACK_BF16], (double) b[POOL_STACK_BF16] / 1048576.0);
        pool_stack_hc_made = 0;
    }

    // Per-graph cache of the BF16 copy that the cuBLAS BF16 matmul makes of an F32 src1 (multi-token graphs).
    // The hc mixer feeds one normalized [hc_dim, T] tensor to two BF16 GEMMs (hc_down and the 4-wide hc_inject),
    // which converted all of it twice; the second GEMM now reuses the first copy.  Keyed like the Q8_1 cache
    // (tensor, data, stream, size), only the most recent conversion is kept, and it is dropped at graph start.
    // Declared after `pools` so that its pool buffer is released before the pools are destroyed.
    struct bf16_src1_cache_entry {
        const ggml_tensor * src1 = nullptr;
        const void * data = nullptr;
        int stream_no = 0;
        int64_t n = 0;      // the key's element count (the tensor this entry was made for)
        int64_t cap = 0;    // the block's element capacity -- the reuse test, independent of the key's n
        std::unique_ptr<ggml_cuda_pool_alloc<nv_bfloat16>> buf;
    } bf16_src1_cache;

    static void bf16_src1_buf_del(void * p) {
        delete (ggml_cuda_pool_alloc<nv_bfloat16> *) p;
    }
    void bf16_src1_cache_clear() {
        pool_stack_kill(bf16_src1_cache.buf.release());
        bf16_src1_cache.src1 = nullptr;
        bf16_src1_cache.data = nullptr;
        bf16_src1_cache.cap  = 0;
    }

    // Make `root` (a view root, contiguous, n elements) the cached entry and return its BF16 buffer for the
    // caller to fill: the cuBLAS BF16 path converts into it, a fused producer (hc_combine_norm) writes it.
    nv_bfloat16 * bf16_src1_cache_put(const ggml_tensor * root, int64_t n) {
        auto & c = bf16_src1_cache;
        // wip/slab-transient-absorption (step 2b-2): not pinned any more -- `graph_compute` clears this cache
        // on scope exit, so the block never outlives the graph and the slab's wide band may serve it.
        // The replaced block is killed through the pool stack, never freed in place (see pool_stack above).
        //
        // REUSE the block while it is big enough (on the same stream): the converted tensors of a graph are a
        // handful of sizes repeated per layer (`hc_mixed-N`, the fused xn, ...), and the cache holds ONE of them,
        // so replacing it on every layer left a dead-but-blocked block per layer live until the end of the graph
        // (a killed LIFO pool block cannot be freed under a newer one) -- the same class as GitHub issue #290's
        // base copy, and what the reporter measured as the remaining ~1.5 GiB.  Reusing the block is what its
        // free + allocate would have produced anyway, minus the churn.
        if (c.buf != nullptr && c.stream_no == curr_stream_no && c.cap >= n) {
            c.src1 = root;
            c.data = root->data;
            c.n    = n;
            return c.buf->get();
        }
        bf16_src1_cache_clear();
        auto * buf = new ggml_cuda_pool_alloc<nv_bfloat16>(pool(), n);
        pool_stack_push(buf, (void *) buf->get(), bf16_src1_buf_del, (size_t) n * sizeof(nv_bfloat16), POOL_STACK_BF16);
        c.buf       = std::unique_ptr<ggml_cuda_pool_alloc<nv_bfloat16>>(buf);
        c.src1      = root;
        c.data      = root->data;
        c.stream_no = curr_stream_no;
        c.n         = n;
        c.cap       = n;
        return c.buf->get();
    }

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};

// Main per-op CUDA dispatch (defined in ggml-cuda.cu); exposed so extracted fusion
// helpers (e.g. norm-gated.cu) can dispatch a preceding op before their fused kernel.
int  ggml_cuda_get_physical_device(int device);

bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);






// Fusion-window alias check (defined in ggml-cuda.cu): true when none of the output nodes alias
// an input that is not produced inside the window.  Shared by the extracted fusion helpers.
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const bool          is_topk_moe = false);

// Whether a dense MUL_MAT over a quantized src0 will run as MMQ (defined in ggml-cuda.cu).
bool ggml_cuda_mul_mat_takes_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);



// Upstream gate+up+GLU / shared-expert matcher predicate (defined in ggml-cuda.cu).
// thread_scale: the caller's fused arm threads the pair's weight scales into its kernel, so a scaled pair may be
// fused.  The caller that cannot (the shared-expert fusion, one launch over four lanes) leaves it false.
bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                   const ggml_tensor * ffn_gate,
                                   const ggml_tensor * glu,
                                   const ggml_tensor * ffn_up_bias = nullptr,
                                   const ggml_tensor * ffn_gate_bias = nullptr,
                                   const bool          thread_scale = false);

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    // when set (with glu_op == GGML_GLU_OP_NONE), the gate result is written
    // to this separate destination instead of being combined into the main output
    const ggml_tensor * dst_gate = nullptr;
    // SSM conv-input fusion: the matmul output is the last row of an
    // interleaved [conv_kernel_size, channels] conv input. The kernel writes
    // conv_input[cs*c + cs-1] = result and copies the (cs-1) conv states rows
    // from conv_states (a contiguous [(cs-1)*channels] GET_ROWS output) into
    // conv_input[cs*c + k], k < cs-1. The separate CONCAT kernel is skipped.
    const ggml_tensor * conv_input = nullptr;
    const ggml_tensor * conv_states = nullptr;
    int conv_kernel_size = 0;
    // Index x_scale by the destination channel (token), not the source channel
    // (expert). Used for the MoE down x topk-weights fusion.
    bool x_scale_channel_dst = false;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
    // dense row concat (ggml_cuda_mul_mat_row_concat_try_fuse): up to two more weights over the same src1, their rows
    // appended after the rows of src0 in the same launch, each written to its own destination
    const ggml_tensor * cat_x[2] = { nullptr, nullptr };
    ggml_tensor * cat_dst[2] = { nullptr, nullptr };
    // GDN gate / beta epilogue on the row concat (mmvq_gdn_epi_find, mmvq.cu): segment gdn_gate_seg (0 = src0, k + 1 =
    // cat_x[k]) writes softplus(v + gdn_dt[row]) * gdn_a[row], segment gdn_beta_seg writes sigmoid(v); -1: none
    const ggml_tensor * gdn_dt = nullptr;
    const ggml_tensor * gdn_a = nullptr;
    int gdn_gate_seg = -1;
    int gdn_beta_seg = -1;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    const void * dst_gate = nullptr;
    const void * conv_input = nullptr;
    const void * conv_states = nullptr;
    int conv_kernel_size = 0;
    bool x_scale_channel_dst = false;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
    // fused MoE gate/up + GLU (mul_mat_vec_q_moe, 1 token): the GLU output's Q8_1 for the down projection (nullptr = off),
    // its counters and the Q8_1 blocks per expert slot (padded row / QK8_1)
    block_q8_1 * glu_q8 = nullptr;
    int * glu_q8_cnt = nullptr;
    uint32_t glu_q8_stride_channel = 0;
    // the shared-expert lane's GLU output (shared_dst) as Q8_1 for the shared down projection (nullptr = off); its
    // counters follow the routed lanes' (lane index = the number of routed lanes)
    block_q8_1 * shared_glu_q8 = nullptr;
    uint32_t shared_glu_q8_stride = 0;
    // MoE down (1 token) + weighted reduction: the last expert lane of a row block writes
    // red_dst[r] = sum_e ((dst_e[r] * wscale_e) * scale_e) * w_e (red_dst = nullptr: off).  `red_wscale` is the down
    // matmul's own weight scale (ggml_get_src_scale(dst, 0)), which the graph applies as a post-pass kernel over the
    // output this fold consumes in-register: the fold must apply it too, or the reduction silently runs without that
    // operand (issue #408).  It is per-tensor (broadcast) or per-expert (indexed through red_ids, the RAW routing ids,
    // not the expert-cache remap); a per-channel x per-expert scale is not foldable and is declined at ARM time.
    float * red_dst = nullptr;
    const float * red_w = nullptr;
    const float * red_scale = nullptr;
    const float * red_wscale = nullptr;
    const int32_t * red_ids = nullptr;
    uint32_t red_ids_stride = 1;
    bool red_wscale_per_expert = false;
    int * red_cnt = nullptr;
    // GGML_CUDA_MWR_EXACT=0: the fold's pre-r324 fma-contracted sum (the standalone kernels contract too, one knob)
    bool red_contract = false;
    // RDNA2, mul_mat_vec_q_moe: walk the K-blocks once with the rows of a block side by side instead of one
    // (row, K-block) item at a time (set by the launch; GGML_CUDA_MOE_ROWS_ABREAST=0: off)
    bool moe_rows_abreast = false;
    // GDN alpha/beta pair in one mmvf launch (ggml_cuda_gate_beta_bf16_try_fuse): rows >= gb_nrows read gb_x2 and
    // write gb_dst2; rows below write softplus(v + gb_dt[row]) * gb_a[row].
    const void * gb_x2 = nullptr;
    float * gb_dst2 = nullptr;
    const float * gb_dt = nullptr;
    const float * gb_a = nullptr;
    int gb_nrows = 0;
    // 1: the beta rows store sigmoid(v) (the merged ssm_beta_alpha fold, which writes the SIGMOID node's tensor)
    int gb_beta_sig = 0;
    // mmvq row concat GDN epilogue (ggml_cuda_mm_fusion_args_host::gdn_*): reads gb_dt / gb_a; -1: no such segment
    int gdn_gate_seg = -1;
    int gdn_beta_seg = -1;
    // dense row concat (ksplit, 1 token): rows >= cat_row[k] read cat_x[k] and write cat_dst[k], at row - cat_row[k]
    const void * cat_x[2] = { nullptr, nullptr };
    float * cat_dst[2] = { nullptr, nullptr };
    uint32_t cat_row[2] = { 0, 0 };
    // mixed-type row concat (RDNA4, ggml_cuda_mmvq_cat2_ok): cat_x[cat2_k] has type cat2_type and row stride cat2_stride_row
    // (blocks); its row blocks run that type's kernel body (-1: every segment has the launch's type)
    int       cat2_k          = -1;
    ggml_type cat2_type       = GGML_TYPE_COUNT;
    uint32_t  cat2_stride_row = 0;
    // shared-expert gate (ggml_cuda_shexp_gate_sigmoid_try_fuse): one weight row, every block computes the gate dot g[t],
    // then block b writes sma_dst[t][i] = sma_y[t][i] + sma_x[t][i] * sigmoid(g[t]) for its slice of i
    const float * sma_x = nullptr;
    const float * sma_y = nullptr;
    float * sma_dst = nullptr;
    int sma_ne0 = 0;
    int sma_nblk = 0;
    int64_t sma_x_s1 = 0;
    int64_t sma_y_s1 = 0;
    int64_t sma_dst_s1 = 0;
};

struct ggml_cuda_kernel_launch_params {
    dim3 block_nums;
    dim3 block_dims;
    size_t shmem;
    cudaStream_t stream;

    // size_t shmem
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const size_t shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem(shmem_), stream(stream_) {}

    // Some call sites pass ints instead of the required size_t. This 2nd constructor casts int->size_t to avoid these -Wnarrowing warnings.
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const int shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem((size_t)shmem_), stream(stream_) {}
};

#if defined(GGML_CUDA_USE_PDL)
struct ggml_cuda_pdl_config {
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t  cfg;

    ggml_cuda_pdl_config(const ggml_cuda_kernel_launch_params & params) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;

        cfg = {};
        cfg.gridDim          = params.block_nums;
        cfg.blockDim         = params.block_dims;
        cfg.dynamicSmemBytes = params.shmem;
        cfg.stream           = params.stream;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1;
    }

    // Delete due to &attr
    ggml_cuda_pdl_config(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(ggml_cuda_pdl_config&&) = delete;

};

// whether kernel can be launched with PDL on the current device (also honors GGML_CUDA_PDL=0), defined in ggml-cuda.cu
bool ggml_cuda_kernel_can_use_pdl(const void * kernel);

#endif //defined(GGML_CUDA_USE_PDL)

template<typename Kernel, typename... Args>
static __inline__ void ggml_cuda_kernel_launch(Kernel kernel, const ggml_cuda_kernel_launch_params & launch_params, Args&&... args) {
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel))) {
        auto pdl_cfg = ggml_cuda_pdl_config(launch_params);

        CUDA_CHECK(cudaLaunchKernelEx(&pdl_cfg.cfg, kernel, std::forward<Args>(args)... ));
        return;
    }
#endif //defined(GGML_CUDA_USE_PDL)

    kernel<<<launch_params.block_nums, launch_params.block_dims, launch_params.shmem, launch_params.stream>>>(std::forward<Args>(args)... );
    CUDA_CHECK(cudaGetLastError());
}

// wip/slab-transient-absorption: a WIDE-PHASE scratch allocation.  Prefill-only kernels (chunked GDN, QSA3,
// ...) allocate their workspace through the pool, which retains the high-water mark outside the slab for the
// whole run.  When the wide band is armed, serve the block from it instead (LIFO; released at the
// prefill -> decode transition), so the bytes come out of the headroom budget and go back to the arena.
// Falls back to the pool while the band is not armed (decode/verify, so a width-pure graph is unchanged).
template<typename T>
struct ggml_cuda_wide_scratch {
    ggml_cuda_pool_alloc<T> pool;
    T *    ptr    = nullptr;
    size_t n      = 0;
    int    device = -1;
    bool   slab   = false;

    ggml_cuda_wide_scratch() = default;
    ggml_cuda_wide_scratch(ggml_backend_cuda_context & c, size_t n_) : pool(c.pool()), n(n_), device(c.device) {
        alloc(n_);
    }

    T * alloc(size_t n_) {
        n = n_;
        if (n > 0 && ggml_cuda_slab_wide_available(device)) {
            size_t gen = 0;
            void * p = ggml_cuda_slab_wide_aux_alloc(device, n * sizeof(T), &gen);
            if (p != nullptr) {
                ptr  = (T *) p;
                slab = true;
                return ptr;
            }
        }
        if (n > 0) {
            pool.alloc(n);
            ptr = pool.get();
        }
        return ptr;
    }
    ~ggml_cuda_wide_scratch() {
        if (slab) {
            ggml_cuda_slab_wide_aux_free(device, ptr, n * sizeof(T));
        }
    }
    ggml_cuda_wide_scratch(const ggml_cuda_wide_scratch &) = delete;
    ggml_cuda_wide_scratch & operator=(const ggml_cuda_wide_scratch &) = delete;

    T * get() const { return ptr; }
};
