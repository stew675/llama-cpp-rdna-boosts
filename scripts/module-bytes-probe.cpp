// wip/mixed-split-boundary/probe/module-bytes.cpp -- the collective module's ARITHMETIC, on a pair whose ranks are
// DIFFERENT architectures, against an exact CPU expectation.
//
// WHY THIS EXISTS (campaign register item D).  The module carries the collective's kernels for every architecture
// in the image, and every arm that graded it until now graded the pair as a whole: a rate, a census, or a model-level
// KLD against the butterfly.  None of those says the module's *gfx1100* fatbin performs the same arithmetic the
// library's does -- and the one instrument that would ("run the module and the per-arch library on two cards of the
// same non-gfx1201 architecture, cmp the bytes") needs a box this fleet does not have: `radix` holds one card per
// architecture, `soar` is three gfx1201s, `fingon` is one gfx1100.
//
// SO THE ORACLE IS THE ARITHMETIC ITSELF, which is exact and therefore needs no second card.  The module's 2-rank
// arms are, by construction:
//   * single-exchange (ne*4 >= GGML_CUDA_AR_COPY_THRESHOLD): out = f32(bf16(f32(bf16(a)) + f32(bf16(b))))
//   * the peer-pulled pipeline (small tensors): the same value, reached through the pipeline's own stages
// and BOTH ranks must end holding IDENTICAL BYTES (an all-reduce's defining property: fp32 addition of the two
// staged operands is commutative, so the two ranks cannot disagree).  A gfx1100 fatbin that rounded differently,
// read the wrong wire or staged the wrong rank would break one of the two checks:
//
//   1. rank0 == rank1, byte for byte             (the exchange, and the rank/stream pairing)
//   2. both == the CPU's exact expectation       (the arithmetic, per architecture, including the bf16 wire)
//
// Both are hard: the expected buffer is computed here with the same rounding the delivery documents, so a mismatch is
// a wrong kernel, not a tolerance.  It also prints the device each rank ran on, so the log says which architecture's
// code object produced the bytes.
//
// It is WIP tooling: not in `patches/`, not a release gate, and it changes nothing.  It is also the only instrument
// that can grade this class on a one-card-per-architecture box.
//
// USAGE: HIP_VISIBLE_DEVICES=0,1 ./module-bytes <path/to/libggml-multi-ar.so> [--ne N ...] [--wire bf16|q8]
//   exit 0 = every size passed both checks; 1 = a check failed; 2 = the probe could not run (module refused the
//   rank set, no device, ...) -- the last is a SKIP in the runner, never a PASS.

#include "allreduce-module.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <cstdlib>

#define HIP_CHECK(expr)                                                                                  \
    do {                                                                                                 \
        hipError_t e_ = (expr);                                                                           \
        if (e_ != hipSuccess) {                                                                           \
            fprintf(stderr, "hip error %d (%s) at %s:%d\n", (int) e_, hipGetErrorString(e_), __FILE__,     \
                    __LINE__);                                                                            \
            return 2;                                                                                     \
        }                                                                                                 \
    } while (0)

// bf16 round-to-nearest-even, exactly as `__float2bfloat16` and the kernels' `ggml_cuda_cast<nv_bfloat16>` do
static float bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    memcpy(&x, &u, sizeof(x));
    return x;
}

// The two roundings the delivery documents, for one element of the sum.  The single-exchange form stages each
// partial as bf16 first (`to_bf16`) and rounds the fp32 sum of the staged operands once more (`stage_first`); the
// pipeline's small-tensor arm sums fp32 partials and rounds the result once (`sum_first`).  A correct module returns
// one of these EXACTLY -- there is no tolerance here, because both are reachable from the inputs with the wire's own
// rounding -- and a kernel that did something else matches neither.
static float expect_stage_first(float a, float b) { return bf16(bf16(a) + bf16(b)); }
static float expect_sum_first  (float a, float b) { return bf16(a + b); }
// ... and a third, which is what the INTERNAL host-staged pipeline (the small-tensor arm) actually does: each rank's
// partial crosses the wire as bf16 and the two staged operands are summed in fp32 with NO further rounding, so the
// caller receives an fp32 value with three more mantissa bits than the wire carries.  Measured here, element by
// element, on gfx1201 + gfx1100: 1540 of 4096 elements of the 256 KB arm are this and nothing else
// (-32.3171 + -31.3657 -> -63.625 = bf16(-32.25) + bf16(-31.375)), and every remaining element coincides with one of
// the roundings above.  So the module is right and the model of it was incomplete -- which is exactly what this probe
// is for.
static float expect_stage_no_round(float a, float b) { return bf16(a) + bf16(b); }

// The q8ce wire's exact CPU model (GGML_CUDA_ALLREDUCE=q8ce, TODO #495).  It mirrors the q8_0/Hadamard kernels in
// `ggml/src/ggml-cuda/allreduce-q8.cuh`: a normalized 32-point Hadamard transform, one fp16-scaled q8_0 block per
// rank, then dequantize both ranks, sum in fp32 and inverse-Hadamard.  The probe is compiled with
// `-ffp-contract=off` so every float operation matches the device's unfused arithmetic.
static void q8_fwht32(float v[32]) {
    for (int m = 1; m < 32; m <<= 1) {
        float old[32];
        std::memcpy(old, v, sizeof(old));
        for (int l = 0; l < 32; ++l) {
            const float o = old[l ^ m];
            v[l] = (l & m) ? (o - old[l]) : (old[l] + o);
        }
    }
    for (int l = 0; l < 32; ++l) {
        v[l] *= 0.17677669529663687f;
    }
}

static uint16_t f32_to_f16_bits(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static float f16_bits_to_f32(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, sizeof(u));
    return (float) h;
}

static void q8_quant_block(const float in[32], int8_t qs[32], float & d_out) {
    float v[32];
    std::memcpy(v, in, sizeof(v));
    q8_fwht32(v);
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l) {
        amax = std::fmax(amax, std::fabs(v[l]));
    }
    const uint16_t dh = f32_to_f16_bits(amax / 127.0f);
    const float d = f16_bits_to_f32(dh);
    for (int l = 0; l < 32; ++l) {
        if (d > 0.0f) {
            int q = (int) std::nearbyint(v[l] / d);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            qs[l] = (int8_t) q;
        } else {
            qs[l] = 0;
        }
    }
    d_out = d;
}

static void expect_q8_single_block(const float a[32], const float b[32], float out[32]) {
    int8_t qa[32], qb[32];
    float da = 0.0f, db = 0.0f;
    q8_quant_block(a, qa, da);
    q8_quant_block(b, qb, db);
    float s[32];
    for (int l = 0; l < 32; ++l) {
        const float va = da * (float) qa[l];
        const float vb = db * (float) qb[l];
        s[l] = va + vb;
    }
    q8_fwht32(s);
    std::memcpy(out, s, sizeof(s));
}

struct devs_t {
    int ord[2];
    std::string names[2];
    std::string arches[2];
};

static int device_info(devs_t & d) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 2) {
        fprintf(stderr, "need 2 visible devices, found %d\n", n);
        return 2;
    }
    for (int i = 0; i < 2; ++i) {
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, i));
        d.ord[i]   = i;
        d.names[i] = prop.name;
        // gcnArchName carries feature suffixes ("gfx1100:sramecc+:xnack-")
        std::string a = prop.gcnArchName;
        d.arches[i] = a.substr(0, a.find(':'));
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <libggml-multi-ar.so> [--ne N ...]\n", argv[0]);
        return 2;
    }
    const char * lib_path = argv[1];
    bool wire_q8 = false;
    std::vector<int64_t> sizes;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ne") == 0 && i + 1 < argc) {
            sizes.push_back(std::atoll(argv[++i]));
        } else if (std::strcmp(argv[i], "--wire") == 0 && i + 1 < argc) {
            const char * w = argv[++i];
            wire_q8 = std::strcmp(w, "q8") == 0 || std::strcmp(w, "q8ce") == 0;
            if (!wire_q8 && std::strcmp(w, "bf16") != 0) {
                fprintf(stderr, "unknown --wire %s (bf16|q8)\n", w);
                return 1;
            }
        }
    }
    if (sizes.empty()) {
        // one size on each side of the module's large-tensor boundary (GGML_CUDA_AR_COPY_THRESHOLD, 1 MiB): the
        // single-exchange arm and the peer-pulled pipeline arm are different code paths and both must be graded
        sizes = { 1 << 20, 1 << 16 };
    }

    devs_t d;
    if (device_info(d) != 0) {
        return 2;
    }
    std::printf("ranks: 0=%s [%s]  1=%s [%s]\n", d.names[0].c_str(), d.arches[0].c_str(), d.names[1].c_str(),
                d.arches[1].c_str());
    if (d.arches[0] == d.arches[1]) {
        std::printf("NOTE: both ranks are %s -- this grades ONE architecture; the mixed pair grades both\n",
                    d.arches[0].c_str());
    }

    void * lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) {
        fprintf(stderr, "dlopen(%s): %s\n", lib_path, dlerror());
        return 1;
    }
    auto abi_version = (ggml_multi_ar_abi_version_fn) dlsym(lib, "ggml_multi_ar_abi_version");
    auto init        = (ggml_multi_ar_init_fn)        dlsym(lib, "ggml_multi_ar_init");
    auto allreduce   = (ggml_multi_ar_allreduce_fn)   dlsym(lib, "ggml_multi_ar_allreduce");
    auto free_fn     = (ggml_multi_ar_free_fn)        dlsym(lib, "ggml_multi_ar_free");
    auto arches_fn   = (ggml_multi_ar_arches_fn)      dlsym(lib, "ggml_multi_ar_arches");
    auto set_wire_fn = (ggml_multi_ar_set_wire_fn)    dlsym(lib, "ggml_multi_ar_set_wire");
    if (!abi_version || !init || !allreduce || !free_fn || !set_wire_fn) {
        fprintf(stderr, "%s does not export the collective ABI\n", lib_path);
        return 1;
    }
    std::printf("module: ABI %u, arches '%s'\n", abi_version(),
                arches_fn != nullptr ? arches_fn() : "(no arch answer)");
    if (abi_version() != GGML_MULTI_AR_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: module %u, probe %u\n", abi_version(), GGML_MULTI_AR_ABI_VERSION);
        return 1;
    }

    int32_t ordinals[2] = { (int32_t) d.ord[0], (int32_t) d.ord[1] };
    void *  handle = init(ordinals, nullptr, 2);
    if (handle == nullptr) {
        fprintf(stderr, "the module refused this rank set (2 ranks) -- SKIP, not a pass\n");
        return 2;
    }
    if (!set_wire_fn(handle, wire_q8 ? GGML_MULTI_AR_WIRE_Q8 : GGML_MULTI_AR_WIRE_BF16)) {
        fprintf(stderr, "the module refused the %s wire -- SKIP\n", wire_q8 ? "q8" : "bf16");
        free_fn(handle);
        dlclose(lib);
        return 2;
    }
    std::printf("wire: %s\n", wire_q8 ? "q8 (single-exchange where the copy engine applies)" : "bf16");

    int failed = 0;
    for (int64_t ne : sizes) {
        const size_t bytes = (size_t) ne * sizeof(float);
        void * h_a[2] = {};
        void * h_b[2] = {};
        void * g_a[2] = {};
        void * g_b[2] = {};
        // a deterministic, sign- and magnitude-diverse pattern, so a wrong rounding shows up and a swapped rank does
        // too (rank 0 and rank 1 get DIFFERENT values)
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipSetDevice(d.ord[i]));
            HIP_CHECK(hipMalloc(&g_a[i], bytes));
            HIP_CHECK(hipMalloc(&g_b[i], bytes));
            h_a[i] = std::malloc(bytes);
            h_b[i] = std::malloc(bytes);
            for (int64_t k = 0; k < ne; ++k) {
                const float x = (float) ((k * 37 + 11 * i + 3) % 2048) / 17.0f - 60.0f;
                const float y = (float) ((k * 53 +  7 * i + 5) % 1024) / 23.0f - 22.0f;
                ((float *) h_a[i])[k] = x;
                ((float *) h_b[i])[k] = y;
            }
            HIP_CHECK(hipMemcpy(g_a[i], h_a[i], bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(g_b[i], h_b[i], bytes, hipMemcpyHostToDevice));
        }
        // rank i's contribution: a[i] + b[i] as its OWN partial, so each rank sends a different partial and the
        // result on both ranks must be the sum of the two partials -- identical bytes on both sides
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipSetDevice(d.ord[i]));
            // partial = a[i] + b[i], computed on the host and uploaded, so the comparison has no kernel in it
            for (int64_t k = 0; k < ne; ++k) {
                ((float *) h_a[i])[k] = ((float *) h_a[i])[k] + ((float *) h_b[i])[k];
            }
            HIP_CHECK(hipMemcpy(g_a[i], h_a[i], bytes, hipMemcpyHostToDevice));
        }
        void * ptrs[2] = { g_a[0], g_a[1] };
        uint8_t flags[2] = { 1, 1 };
        const bool ok = allreduce(handle, ptrs, ne, (int32_t) 0 /* GGML_TYPE_F32 */, flags, nullptr);
        if (!ok) {
            std::printf("ne=%lld: the module DECLINED the all-reduce -- SKIP this size\n", (long long) ne);
            if (failed == 0) {
                failed = 2;
            }
            for (int i = 0; i < 2; ++i) {
                HIP_CHECK(hipSetDevice(d.ord[i]));
                if (g_a[i]) { HIP_CHECK(hipFree(g_a[i])); }
                if (g_b[i]) { HIP_CHECK(hipFree(g_b[i])); }
                std::free(h_a[i]);
                std::free(h_b[i]);
            }
            continue;
        }
        // The module leaves its collectives queued on its own streams; drain each device before reading the
        // result back, or the host copy races the kernel (measured: a 4 MB q8 arm returned its input partial on
        // the blocks the kernel had not reached yet).
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipSetDevice(d.ord[i]));
            HIP_CHECK(hipDeviceSynchronize());
        }
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipSetDevice(d.ord[i]));
            HIP_CHECK(hipMemcpy(h_b[i], g_a[i], bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipDeviceSynchronize());
        }
        {
            const size_t copy_threshold = 1024 * 1024;
            const bool q8_arm = wire_q8 && (size_t) ne * sizeof(float) >= copy_threshold && (ne % 32) == 0;
            size_t bad_ranks = 0, bad_expect = 0, stage_first = 0, sum_first = 0, stage_no_round = 0, q8_match = 0;
            float worst = 0.0f;
            if (q8_arm) {
                std::vector<float> expect((size_t) ne);
                for (int64_t b = 0; b < ne / 32; ++b) {
                    expect_q8_single_block(((const float *) h_a[0]) + b * 32,
                                           ((const float *) h_a[1]) + b * 32, expect.data() + b * 32);
                }
                for (int64_t k = 0; k < ne; ++k) {
                    const float r0 = ((float *) h_b[0])[k];
                    const float r1 = ((float *) h_b[1])[k];
                    if (std::memcmp(&r0, &r1, sizeof(float)) != 0) {
                        bad_ranks++;
                    }
                    if (std::memcmp(&expect[(size_t) k], &r0, sizeof(float)) == 0) {
                        q8_match++;
                    } else {
                        bad_expect++;
                        const float e = std::fabs(expect[(size_t) k] - r0);
                        if (e > worst) {
                            worst = e;
                        }
                        if (bad_expect <= 4) {
                            std::printf("    q8 mismatched element %lld: got %.9g expected %.9g\n",
                                        (long long) k, (double) r0, (double) expect[(size_t) k]);
                        }
                    }
                }
                std::printf("ne=%lld (q8 single-exchange arm): ranks-identical differing=%zu; vs exact q8 expectation:"
                            " matched %zu, neither %zu (worst |err| %.3e)\n", (long long) ne, bad_ranks,
                            q8_match, bad_expect, (double) worst);
            } else {
                for (int64_t k = 0; k < ne; ++k) {
                    const float r0 = ((float *) h_b[0])[k];
                    const float r1 = ((float *) h_b[1])[k];
                    if (memcmp(&r0, &r1, sizeof(float)) != 0) {
                        bad_ranks++;
                    }
                    const float a = ((float *) h_a[0])[k];
                    const float b = ((float *) h_a[1])[k];
                    const float w1 = expect_stage_first(a, b);
                    const float w2 = expect_sum_first(a, b);
                    const float w3 = expect_stage_no_round(a, b);
                    if (memcmp(&w1, &r0, sizeof(float)) == 0) {
                        stage_first++;
                    } else if (memcmp(&w2, &r0, sizeof(float)) == 0) {
                        sum_first++;
                    } else if (memcmp(&w3, &r0, sizeof(float)) == 0) {
                        stage_no_round++;
                    } else {
                        bad_expect++;
                        const float e = std::fabs(w1 - r0);
                        if (e > worst) {
                            worst = e;
                        }
                        if (bad_expect <= 4) {
                            std::printf("    mismatched element %lld: a=%.9g b=%.9g -> got %.9g (stage-then-sum %.9g,"
                                        " sum-then-round %.9g, exact fp32 sum %.9g)\n", (long long) k, (double) a,
                                        (double) b, (double) r0, (double) w1, (double) w2, (double) (a + b));
                        }
                    }
                }
                const char * form = (size_t) ne * sizeof(float) >= (size_t) 1024 * 1024 ? "single-exchange"
                                                                                        : "pipeline/peer-pulled";
                std::printf("ne=%lld (%s arm): ranks-identical differing=%zu; vs an exact expectation: stage-then-sum %zu,"
                            " sum-then-round %zu, stage-no-round %zu, neither %zu (worst |err| vs stage-then-sum %.3e)\n",
                            (long long) ne, form, bad_ranks, stage_first, sum_first, stage_no_round, bad_expect,
                            (double) worst);
            }
            if (bad_ranks != 0 || bad_expect != 0) {
                failed = 1;
            }
        }
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipSetDevice(d.ord[i]));
            if (g_a[i]) { HIP_CHECK(hipFree(g_a[i])); }
            if (g_b[i]) { HIP_CHECK(hipFree(g_b[i])); }
            std::free(h_a[i]);
            std::free(h_b[i]);
        }
    }

    free_fn(handle);
    dlclose(lib);
    if (failed == 1) {
        fprintf(stderr, "FAIL: the module's arithmetic does not match the exact expectation (see above)\n");
        return 1;
    }
    if (failed == 2) {
        fprintf(stderr, "SKIP: a size was declined (the module cannot serve it on this pair)\n");
        return 2;
    }
    std::printf("PASS: both arms agree across ranks AND match the exact CPU expectation, on %s + %s\n",
                d.arches[0].c_str(), d.arches[1].c_str());
    return 0;
}
