// wip/mixed-ce-allreduce/probe/convcheck.cpp -- campaign measurement 7.2: is `GGML_OP_CPY`'s f32 -> bf16 the
// SAME BYTES as `ggml_get_to_bf16_cuda(GGML_TYPE_F32)`?
//
// WHY IT MATTERS: the homogeneous copy-engine arm stages its wire with `to_bf16` (`ggml-cuda.cu`, the CE
// implementation), while the proposed `mixedce` arm converts with a one-node `CPY` graph on each rank's own
// backend.  If those two conversions differ, a mixed split differs from a homogeneous one for a reason that has
// nothing to do with mixing, and the wire A/B is unreadable.
//
// HOW: 4 MiB of f32 (a deterministic pattern that exercises bf16 rounding, incl. ties) is converted TWICE on the
// same device -- once through a real `GGML_OP_CPY` node, once by calling the exported `ggml_get_to_bf16_cuda`
// function pointer (the one the CE arm uses) on a stream -- and the two 2 MiB bf16 buffers are compared byte for
// byte.  WIP tooling: not in `patches/`, not a gate.
//
// USAGE: ./convcheck DEVICE LIBPATH            (e.g. ./convcheck ROCm0 libggml-hip-gfx1201.so)

#include "ggml.h"
#include "ggml-backend.h"

#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s DEVICE LIBPATH\n", argv[0]);
        return 2;
    }
    const char * dev_name = argv[1];
    const char * lib_path = argv[2];

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name);
    if (dev == nullptr) {
        fprintf(stderr, "device '%s' not found\n", dev_name);
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

    const int64_t ne = 1024 * 1024;                 // 4 MiB of f32 -> 2 MiB of bf16
    const size_t bytes_f32 = (size_t) ne * 4;
    const size_t bytes_bf16 = (size_t) ne * 2;

    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  ne);
    ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, ne);
    ggml_backend_buffer_t buf_src = ggml_backend_alloc_buffer(be, bytes_f32);
    ggml_backend_buffer_t buf_dst = ggml_backend_alloc_buffer(be, bytes_bf16);
    ggml_backend_tensor_alloc(buf_src, src, ggml_backend_buffer_get_base(buf_src));
    ggml_backend_tensor_alloc(buf_dst, dst, ggml_backend_buffer_get_base(buf_dst));

    // A pattern that exercises bf16 rounding: every value is a float built from a pseudo-random 24-bit
    // mantissa in a bounded exponent range, so both round-to-even ties and ordinary roundings occur.
    std::vector<float> host_src(ne);
    uint32_t s = 0x12345678u;
    for (int64_t i = 0; i < ne; i++) {
        s = s * 1664525u + 1013904223u;
        const uint32_t mant = s & 0x7FFFFFu;                  // 23 mantissa bits
        const int32_t  ex   = 120 + (int32_t) ((s >> 23) % 16); // exponents straddling 1.0
        const uint32_t sign = (s >> 27) & 1u;
        const uint32_t bits = (sign << 31) | ((uint32_t) ex << 23) | mant;
        float v;
        memcpy(&v, &bits, sizeof(v));
        if (i % 97 == 0) { v = (float) i / 128.0f; }           // some exact values too
        host_src[i] = v;
    }
    ggml_backend_tensor_set(src, host_src.data(), 0, bytes_f32);

    // ---- path 1: a real GGML_OP_CPY node (f32 -> bf16) through the backend -------------------------
    // ggml_cast() would create its OWN output tensor, which under no_alloc has no buffer; cpy into the
    // destination that is actually allocated.
    ggml_tensor * cast = ggml_cpy(ctx, src, dst);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cast);
    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    std::vector<unsigned char> cpy_bytes(bytes_bf16);
    ggml_backend_tensor_get(dst, cpy_bytes.data(), 0, bytes_bf16);

    // ---- path 2: ggml_get_to_bf16_cuda, the CE arm's staging conversion ----------------------------
    void * handle = dlopen(lib_path, RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) {
        handle = dlopen(lib_path, RTLD_LAZY);
    }
    if (handle == nullptr) {
        fprintf(stderr, "dlopen(%s): %s\n", lib_path, dlerror());
        return 1;
    }
    // void (*)(const void *, nv_bfloat16 *, int64_t, cudaStream_t) -- the pointer types are opaque here
    using to_bf16_fn = void (*)(const void *, void *, int64_t, void *);
    to_bf16_fn to_bf16 = nullptr;
    // ggml_get_to_bf16_cuda(ggml_type)
    using getter_fn = to_bf16_fn (*)(int);
    getter_fn getter = (getter_fn) dlsym(handle, "_Z21ggml_get_to_bf16_cuda9ggml_type");
    if (getter == nullptr) {
        fprintf(stderr, "dlsym ggml_get_to_bf16_cuda: %s\n", dlerror());
        return 1;
    }
    to_bf16 = getter((int) GGML_TYPE_F32);
    if (to_bf16 == nullptr) {
        fprintf(stderr, "ggml_get_to_bf16_cuda(F32) returned null\n");
        return 1;
    }

    int ord = -1;
    {
        ggml_backend_dev_props p;
        ggml_backend_dev_get_props(dev, &p);
        int n = 0;
        (void) hipGetDeviceCount(&n);
        for (int i = 0; i < n; i++) {
            hipDeviceProp_t dp;
            (void) hipGetDeviceProperties(&dp, i);
            char buf[64];
            snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", dp.pciDomainID, dp.pciBusID, dp.pciDeviceID, 0);
            if (p.device_id && strcmp(buf, p.device_id) == 0) { ord = i; }
        }
    }
    if (ord < 0) { fprintf(stderr, "ordinal not resolved\n"); return 1; }
    (void) hipSetDevice(ord);

    void * raw_bf16 = nullptr;
    if (hipMalloc(&raw_bf16, bytes_bf16) != hipSuccess) { fprintf(stderr, "hipMalloc failed\n"); return 1; }
    hipStream_t st = nullptr;
    (void) hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    to_bf16(ggml_backend_buffer_get_base(buf_src), raw_bf16, ne, (void *) st);
    if (hipStreamSynchronize(st) != hipSuccess) { fprintf(stderr, "stream sync failed\n"); return 1; }
    std::vector<unsigned char> raw_bytes(bytes_bf16);
    (void) hipMemcpy(raw_bytes.data(), raw_bf16, bytes_bf16, hipMemcpyDeviceToHost);

    // ---- the comparison ----------------------------------------------------------------------------
    size_t diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < bytes_bf16; i++) {
        if (cpy_bytes[i] != raw_bytes[i]) {
            if (first == SIZE_MAX) { first = i; }
            diff++;
        }
    }
    printf("device %s: %lld f32 -> bf16 elements (%zu bytes compared)\n", ggml_backend_dev_name(dev),
           (long long) ne, bytes_bf16);
    printf("  GGML_OP_CPY (ggml_cast)      : %zu differing bytes\n", diff);
    printf("  ggml_get_to_bf16_cuda(F32)   : %s\n", "same comparison");
    if (diff == 0) {
        printf("  VERDICT: BIT-IDENTICAL\n");
    } else {
        printf("  VERDICT: DIFFERENT (%zu bytes, first at %zu)\n", diff, first);
        const size_t e = first / 2;
        printf("  element %zu: f32=%.9g  cpy=0x%02x%02x  to_bf16=0x%02x%02x\n", e, host_src[e],
               cpy_bytes[2*e+1], cpy_bytes[2*e], raw_bytes[2*e+1], raw_bytes[2*e]);
    }

    hipFree(raw_bf16);
    hipStreamDestroy(st);
    ggml_backend_buffer_free(buf_src);
    ggml_backend_buffer_free(buf_dst);
    ggml_backend_free(be);
    ggml_free(ctx);
    return diff == 0 ? 0 : 1;
}
