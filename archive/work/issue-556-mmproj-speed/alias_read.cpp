// Direct GPU read-bandwidth probe for archive/work/issue-556-mmproj-speed (step 2).
//
// Reads a host buffer through its HIP device alias (the same UVA mapped-host path the MoE
// cold read uses) and a VRAM control buffer, at 0 / <ballast> / 0 MiB of VRAM held in the
// same process.  It answers whether the card/driver's host-access path itself changes with
// free VRAM, before blaming any llama.cpp flag.
//
// Build:
//   /opt/rocm-10.2.0-gfx120X/bin/hipcc -O2 --offload-arch=gfx1201 \
//       -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -o /tmp/alias_read alias_read.cpp
// Run:
//   HIP_VISIBLE_DEVICES=0 /tmp/alias_read {thp|hostmalloc} [size_mb] [ballast_mb] [reps]
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <unistd.h>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void read_kernel(const uint64_t * __restrict__ src, uint64_t * __restrict__ sink,
                            size_t n_words, int reps, int stride_mix) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nthreads = (size_t) gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        for (size_t i = tid; i < n_words; i += nthreads) {
            // optional fixed permutation to avoid purely sequential stream behaviour
            size_t j = stride_mix ? ((i * 16777619ull) ^ (i >> 7)) % n_words : i;
            acc += src[j];
        }
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

static double bench_copy(void * dst, const void * src_host, const void * src_alias, size_t chunk, int reps,
                         hipMemcpyKind kind, bool use_alias) {
    hipStream_t s;
    CK(hipStreamCreate(&s));
    const void * src = use_alias ? src_alias : src_host;
    // warm up
    CK(hipMemcpyAsync(dst, src, chunk, kind, s));
    CK(hipStreamSynchronize(s));
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    CK(hipEventRecord(a, s));
    for (int r = 0; r < reps; ++r) {
        CK(hipMemcpyAsync(dst, src, chunk, kind, s));
    }
    CK(hipEventRecord(b, s));
    CK(hipEventSynchronize(b));
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, a, b));
    CK(hipStreamDestroy(s));
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    return ((double) chunk * (double) reps) / 1e9 / (ms / 1e3);
}

static double bench(const void * ptr, size_t bytes, int reps, int stride_mix, int grid, int block) {
    const size_t n_words = bytes / sizeof(uint64_t);
    uint64_t * sink = nullptr;
    CK(hipMalloc((void **) &sink, (size_t) grid * sizeof(uint64_t)));
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    // warm up (also faults pages / fills TLB once)
    read_kernel<<<grid, block>>>((const uint64_t *) ptr, sink, n_words, 1, stride_mix);
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(a));
    read_kernel<<<grid, block>>>((const uint64_t *) ptr, sink, n_words, reps, stride_mix);
    CK(hipEventRecord(b));
    CK(hipEventSynchronize(b));
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, a, b));
    CK(hipFree(sink));
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    const double gb = ((double) bytes * (double) reps) / 1e9;
    return gb / (ms / 1e3);
}

int main(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "thp";
    const size_t size_mb = argc > 2 ? (size_t) atoll(argv[2]) : 256;
    const size_t ballast_mb = argc > 3 ? (size_t) atoll(argv[3]) : 860;
    const int reps = argc > 4 ? atoi(argv[4]) : 10;
    const size_t bytes = size_mb * 1024ULL * 1024ULL;

    void * host = nullptr;
    bool registered = false;
    if (strcmp(mode, "thp") == 0) {
        host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (host == MAP_FAILED) { perror("mmap"); return 1; }
        (void) madvise(host, bytes, MADV_HUGEPAGE);
        memset(host, 0x5a, bytes);   // populate before pin (same order as the pool)
        CK(hipHostRegister(host, bytes, hipHostRegisterPortable | hipHostRegisterMapped));
        registered = true;
    } else if (strcmp(mode, "hostmalloc") == 0) {
        CK(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocPortable));
        memset(host, 0x5a, bytes);
    } else {
        printf("mode: thp|hostmalloc\n");
        return 2;
    }
    void * alias = nullptr;
    if (hipHostGetDevicePointer(&alias, host, 0) != hipSuccess || alias == nullptr) {
        alias = host;   // UVA fallback, as the delivery does
        (void) hipGetLastError();
    }
    printf("mode=%s size=%zu MiB ballast=%zu MiB alias=%p ptr=%p\n", mode, size_mb, ballast_mb, alias, host);

    void * vram = nullptr;
    CK(hipMalloc(&vram, bytes));
    CK(hipMemset(vram, 0x33, bytes));
    CK(hipDeviceSynchronize());

    const int grid = 256, block = 256;
    // raw host alias sequential and mixed
    auto report = [&](const char * tag) {
        double hs = bench(alias, bytes, reps, 0, grid, block);
        double hm = bench(alias, bytes, reps, 1, grid, block);
        double vs = bench(vram,  bytes, reps, 0, grid, block);
        const size_t chunk_small = 2ULL * 1024 * 1024;
        const int    reps_small  = 32;
        double c_d2d_alias = bench_copy(vram, host, alias, chunk_small, reps_small, hipMemcpyDeviceToDevice, true);
        double c_h2d_host  = bench_copy(vram, host, alias, chunk_small, reps_small, hipMemcpyHostToDevice, false);
        double c_d2d_vram  = bench_copy(vram, vram, alias, chunk_small, reps_small, hipMemcpyDeviceToDevice, false);
        printf("%s host-seq %.2f GB/s  host-mix %.2f GB/s  vram-seq %.2f GB/s | copy2M d2d-alias %.2f  h2d-host %.2f  d2d-vram %.2f GB/s\n",
               tag, hs, hm, vs, c_d2d_alias, c_h2d_host, c_d2d_vram);
        fflush(stdout);
    };
    report("no-ballast ");
    if (const char * ss = getenv("SLEEP_AFTER_S")) {
        int sec = atoi(ss);
        if (sec > 0) {
            sleep((unsigned) sec);
            report("after-sleep");
        }
    }

    void * ballast = nullptr;
    if (ballast_mb > 0) {
        CK(hipMalloc(&ballast, ballast_mb * 1024ULL * 1024ULL));
        CK(hipMemset(ballast, 0x77, ballast_mb * 1024ULL * 1024ULL));
        CK(hipDeviceSynchronize());
        report("ballast    ");
        CK(hipFree(ballast));
        CK(hipDeviceSynchronize());
        report("after-free ");
    }

    CK(hipFree(vram));
    if (registered) {
        CK(hipHostUnregister(host));
        munmap(host, bytes);
    } else {
        CK(hipHostFree(host));
    }
    return 0;
}
