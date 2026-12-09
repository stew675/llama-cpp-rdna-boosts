// wip/mixed-ce-allreduce/probe/arbytes.cpp -- campaign measurement S1: does the COLLECTIVE MODULE's all-reduce
// produce the same BYTES as the per-arch backend library's own instance, on one architecture?
//
// WHY IT MATTERS: step S1 of the plan of record (README sec 14) builds `libggml-hip-ar.so`, a module that holds
// only the collective's kernels for every image architecture.  The design is only sound if the module's kernel
// for an architecture IS the kernel the backend library runs there: same arithmetic, same wire, same rounding.
// A size measurement alone cannot show that, and a text arm cannot either (a two-rank sum that rounds
// differently is still a plausible answer).  So this probe runs the real pipeline TWICE, once from each library,
// and compares the result buffers byte for byte -- the `convcheck.cpp` pattern.
//
// HOW: both arms get the same devices, the same input pattern, and the same sizes.  The pipeline entry points
// (`ggml_cuda_ar_pipeline_init`, `ggml_cuda_ar_allreduce`) are `dlsym`ed from the library named on the command
// line, so the SAME host code drives whichever fatbin the library holds.  Three sizes cover both transports:
// below 1 MB the chunked kernel path (the kernel does the conversion), at and above it the copy-engine path
// (which calls the F32 -> BF16 wire conversion).  Both write an F32 tensor on each rank; the probe dumps every
// rank's buffer to a file, and `cmp` decides.
//
// It is WIP tooling: not in `patches/`, not a gate, not part of the delivery.  It changes nothing.
//
// USAGE: HIP_VISIBLE_DEVICES=0,1 ./arbytes DEVA DEVB LIBPATH OUTPREFIX
//   e.g. HIP_VISIBLE_DEVICES=0,1 ./arbytes ROCm0 ROCm1 ./libggml-hip-gfx1201.so mod-A
//        HIP_VISIBLE_DEVICES=0,1 ./arbytes ROCm0 ROCm1 ./libggml-hip-ar.so     mod-B
//        cmp mod-A.s0.r0 mod-B.s0.r0 && ... (one pair per size per rank)

#include "ggml.h"
#include "ggml-backend.h"

#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

// The two symbols the pipeline exports.  Declared here rather than by including the tree's headers, so this
// probe links against the public ggml API only and can load either library.
typedef void * (*pipeline_init_fn)(const int * devices, size_t n_devices);
typedef void   (*pipeline_free_fn)(void * pipeline);
typedef bool   (*allreduce_fn)(void * pipeline, ggml_backend_t * backends, ggml_tensor ** tensors);
typedef void   (*set_ordinals_fn)(const int * ordinals, int n);

static ggml_backend_dev_t dev_by_name(const char * name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (dev == nullptr) {
        fprintf(stderr, "device '%s' not found; available:\n", name);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            fprintf(stderr, "  %s (%s)\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        }
        exit(1);
    }
    return dev;
}

// The runtime ORDINAL of a ggml device, resolved by PCI bus id: a per-arch library renumbers its own table, so
// a table position is not an ordinal (issue #415), and the module's own map starts out as the identity.
static int ordinal_of(ggml_backend_dev_t dev, int n_ord) {
    ggml_backend_dev_props p;
    ggml_backend_dev_get_props(dev, &p);
    if (p.device_id == nullptr) {
        return -1;
    }
    for (int i = 0; i < n_ord; i++) {
        hipDeviceProp_t hp;
        (void) hipGetDeviceProperties(&hp, i);
        char buf[64];
        snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", hp.pciDomainID, hp.pciBusID, hp.pciDeviceID, 0);
        if (strcmp(buf, p.device_id) == 0) {
            return i;
        }
    }
    return -1;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s DEVA DEVB LIBPATH OUTPREFIX\n", argv[0]);
        return 2;
    }
    const char * name_a = argv[1];
    const char * name_b = argv[2];
    const char * lib_path = argv[3];
    const char * out_prefix = argv[4];

    ggml_backend_load_all();

    ggml_backend_dev_t dev_a = dev_by_name(name_a);
    ggml_backend_dev_t dev_b = dev_by_name(name_b);
    ggml_backend_t be_a = ggml_backend_dev_init(dev_a, nullptr);
    ggml_backend_t be_b = ggml_backend_dev_init(dev_b, nullptr);
    if (be_a == nullptr || be_b == nullptr) {
        fprintf(stderr, "backend init failed\n");
        return 1;
    }

    void * lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", lib_path, dlerror());
        return 1;
    }
    // The pipeline's entry points are C++ symbols (they take a `ggml_backend_t *`), so resolve them by their
    // mangled names.  Both libraries declare the same signatures, so both export the same three names.
    auto p_init = (pipeline_init_fn) dlsym(lib, "_Z26ggml_cuda_ar_pipeline_initPKim");
    auto p_free = (pipeline_free_fn) dlsym(lib, "_Z26ggml_cuda_ar_pipeline_freeP21ggml_cuda_ar_pipeline");
    auto p_ar   = (allreduce_fn)     dlsym(lib,
            "_Z22ggml_cuda_ar_allreduceP21ggml_cuda_ar_pipelinePP12ggml_backendPP11ggml_tensor");
    if (p_init == nullptr || p_free == nullptr || p_ar == nullptr) {
        fprintf(stderr, "%s does not export the pipeline (init=%p free=%p allreduce=%p)\n", lib_path,
                (void *) p_init, (void *) p_free, (void *) p_ar);
        return 1;
    }

    int n_ord = 0;
    (void) hipGetDeviceCount(&n_ord);
    const int ord_a = ordinal_of(dev_a, n_ord);
    const int ord_b = ordinal_of(dev_b, n_ord);
    if (ord_a < 0 || ord_b < 0) {
        fprintf(stderr, "could not resolve ordinals (n=%d a=%d b=%d)\n", n_ord, ord_a, ord_b);
        return 1;
    }

    // The module's support unit maps a table position to a runtime ordinal itself.  Its default is the identity,
    // which is what a two-served-device process needs; install the real map anyway so the arms are pinned to the
    // same physical devices by construction.  The backend library does not export this symbol.
    auto set_ords = (set_ordinals_fn) dlsym(lib, "ggml_hip_ar_module_set_ordinals");
    if (set_ords != nullptr) {
        const int ords[2] = { ord_a, ord_b };
        set_ords(ords, 2);
        printf("module ordinal map installed: [0]=%d [1]=%d\n", ord_a, ord_b);
    }

    // Table positions: the pipeline asserts that a backend's own context index equals the value it is given, so
    // this is the CUDA backend's index for the two served devices.  A process where the per-arch filter served
    // exactly these two devices numbers them 0 and 1.
    const int devices[2] = { 0, 1 };
    printf("lib=%s  A=%s(ord %d)  B=%s(ord %d)\n", lib_path, ggml_backend_dev_name(dev_a), ord_a,
           ggml_backend_dev_name(dev_b), ord_b);

    const int64_t sizes[] = { 8192, 400000, 4194304 };   // 32 KB, 1.6 MB, 16 MB of F32
    const int n_sizes = (int) (sizeof(sizes) / sizeof(sizes[0]));

    for (int s = 0; s < n_sizes; s++) {
        const int64_t ne = sizes[s];
        const size_t bytes = (size_t) ne * sizeof(float);

        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
        ggml_tensor * t_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
        ggml_backend_buffer_t buf_a = ggml_backend_alloc_buffer(be_a, bytes);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_buffer(be_b, bytes);
        ggml_backend_tensor_alloc(buf_a, t_a, ggml_backend_buffer_get_base(buf_a));
        ggml_backend_tensor_alloc(buf_b, t_b, ggml_backend_buffer_get_base(buf_b));

        // A pattern that exercises BF16 rounding: a pseudo-random 24-bit mantissa in a bounded exponent range,
        // so round-to-even ties and ordinary roundings both occur.  Each rank holds a DIFFERENT shard, so the
        // sum is not a constant and a mistake in the exchange cannot cancel out.
        std::vector<float> host_a(ne), host_b(ne);
        uint32_t st = 0x12345678u + (uint32_t) s;
        for (int64_t i = 0; i < ne; i++) {
            st = st * 1664525u + 1013904223u;
            const float mant = (float) ((st >> 8) & 0xffffffu) / (float) 0x1000000u;
            const float expo = (float) ((int) ((st >> 4) % 24) - 12);
            host_a[i] = mant * powf(2.0f, expo);
            st = st * 1664525u + 1013904223u;
            const float mant2 = (float) ((st >> 8) & 0xffffffu) / (float) 0x1000000u;
            host_b[i] = -mant2 * powf(2.0f, expo);
        }
        ggml_backend_tensor_set(t_a, host_a.data(), 0, bytes);
        ggml_backend_tensor_set(t_b, host_b.data(), 0, bytes);

        // Mark both shards as COMPUTE.  The pipeline treats a shard without this flag as INACTIVE and
        // contributes zeros for it (RCCL/meta-backend semantics), which is what a real caller's collective
        // never does -- leaving it off made both ranks sum two zeros.
        t_a->flags |= GGML_TENSOR_FLAG_COMPUTE;
        t_b->flags |= GGML_TENSOR_FLAG_COMPUTE;

        void * p = p_init(devices, 2);
        if (p == nullptr) {
            fprintf(stderr, "pipeline init failed (size %lld)\n", (long long) ne);
            return 1;
        }
        ggml_backend_t     backs[2] = { be_a, be_b };
        ggml_tensor *      tens[2]  = { t_a, t_b };
        const bool ok = p_ar(p, backs, tens);
        ggml_backend_synchronize(be_a);
        ggml_backend_synchronize(be_b);

        char path[512];
        for (int r = 0; r < 2; r++) {
            std::vector<float> got(ne);
            ggml_backend_tensor_get(tens[r], got.data(), 0, bytes);

            // Non-vacuity: both ranks must hold the WIRE's sum, not a copy of their own shard.  The pipeline
            // truncates each shard to BF16 on the wire and adds in F32, so the reference is
            // bf16(a) + bf16(b) in F32 for every element.  A result that merely echoes the local shard, or one
            // whose exchange never ran, cannot match it.
            double maxdiff = 0.0;
            int64_t n_bad = 0;
            for (int64_t i = 0; i < ne; i++) {
                const float ref = ggml_bf16_to_fp32(ggml_fp32_to_bf16(host_a[i])) +
                                  ggml_bf16_to_fp32(ggml_fp32_to_bf16(host_b[i]));
                const double d = (double) got[i] - (double) ref;
                if (d != 0.0) {
                    n_bad++;
                    if (fabs(d) > maxdiff) { maxdiff = fabs(d); }
                }
            }

            snprintf(path, sizeof(path), "%s.s%d.r%d", out_prefix, s, r);
            FILE * f = fopen(path, "wb");
            if (f == nullptr) {
                fprintf(stderr, "cannot write %s\n", path);
                return 1;
            }
            fwrite(got.data(), 1, bytes, f);
            fclose(f);

            if (n_bad != 0) {
                printf("    rank %d: %lld of %lld elements differ from the bf16 wire's sum, worst %.3e\n", r,
                       (long long) n_bad, (long long) ne, maxdiff);
            }
        }
        printf("  size %9lld elems (%zu bytes): ok=%d -> %s.s%d.r{0,1}\n", (long long) ne, bytes, (int) ok,
               out_prefix, s);

        p_free(p);
        ggml_backend_buffer_free(buf_a);
        ggml_backend_buffer_free(buf_b);
        ggml_free(ctx);
    }

    ggml_backend_free(be_a);
    ggml_backend_free(be_b);
    dlclose(lib);
    return 0;
}
