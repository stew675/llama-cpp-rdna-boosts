// Graph replay probe with per-batch timing, to test whether the issue #556 fast/slow state
// (a) exists outside llama.cpp and (b) can be toggled by a companion process.
//
// Build:
//   /opt/rocm-10.2.0-gfx120X/bin/hipcc -O2 --offload-arch=gfx1201 \
//     -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -o /tmp/repro_probe repro_probe.cpp
// Run: HIP_VISIBLE_DEVICES=0 /tmp/repro_probe [nodes] [batches] [reps_per_batch] [mode]
//   env: USE_DR=1 (include system-scope atomic host-flag store), USE_READ=1 (host-alias read)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <unistd.h>
#include <time.h>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void dense_kernel(float * __restrict__ out, const float * __restrict__ in, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    for (int k = 0; k < iters; ++k) v = v * 1.000001f + 0.000001f;
    out[i] = v;
}

__global__ void hostread_kernel(const uint64_t * __restrict__ h, uint64_t * __restrict__ sink,
                                size_t n_words, int iters) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t nt  = (size_t) gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (int k = 0; k < iters; ++k) {
        for (size_t i = tid; i < n_words; i += nt) acc += h[i];
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

// mimics moe_cache_remap_kernel: reads ids, writes remap + lag in mapped host memory,
// block 0 does threadfence_system + system-scope release store to a host flag.
__global__ void dr_kernel(const int32_t * __restrict__ ids, int n, int32_t * __restrict__ remap_host,
                          int32_t * __restrict__ lag_host, int32_t * __restrict__ flag_host, int32_t val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int32_t e = ids[i];
        remap_host[i] = e;
        lag_host[i] = e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        __hip_atomic_store(flag_host, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        atomicExch(flag_host, val);
#endif
    }
}

int main(int argc, char ** argv) {
    int nodes = argc > 1 ? atoi(argv[1]) : 30;
    int batches = argc > 2 ? atoi(argv[2]) : 200;
    int reps = argc > 3 ? atoi(argv[3]) : 100;
    const bool use_dr = getenv("USE_DR") && atoi(getenv("USE_DR"));
    const bool use_read = getenv("USE_READ") && atoi(getenv("USE_READ"));
    int n = 1 << 18;
    float * a = nullptr, * b = nullptr;
    uint64_t * sink = nullptr;
    CK(hipMalloc(&a, (size_t) n * sizeof(float)));
    CK(hipMalloc(&b, (size_t) n * sizeof(float)));
    CK(hipMalloc(&sink, 256 * sizeof(uint64_t)));
    CK(hipMemset(a, 0, (size_t) n * sizeof(float)));

    size_t hbytes = 2ull << 20;
    uint64_t * hbuf = nullptr;
    CK(hipHostMalloc((void **) &hbuf, hbytes, hipHostMallocMapped | hipHostMallocPortable));
    memset(hbuf, 0x5a, hbytes);
    for (size_t i = 0; i < hbytes / sizeof(uint64_t); i++) hbuf[i] = i * 2654435761ull;
    uint64_t * halias = nullptr;
    CK(hipHostGetDevicePointer((void **) &halias, hbuf, 0));

    int32_t * ids_dev = nullptr;
    int32_t * remap_host = nullptr;
    int32_t * lag_host = nullptr;
    int32_t * flag_host = nullptr;
    int32_t * remap_dev = nullptr;
    int32_t * lag_dev = nullptr;
    int32_t * flag_dev = nullptr;
    const int drn = 8;
    if (use_dr) {
        CK(hipMalloc(&ids_dev, 64 * sizeof(int32_t)));
        int32_t ids[64]; for (int i = 0; i < 64; i++) ids[i] = i % 8;
        CK(hipMemcpy(ids_dev, ids, sizeof(ids), hipMemcpyHostToDevice));
        CK(hipHostMalloc((void **) &remap_host, 64 * sizeof(int32_t), hipHostMallocMapped | hipHostMallocPortable));
        CK(hipHostMalloc((void **) &lag_host, 64 * sizeof(int32_t), hipHostMallocMapped | hipHostMallocPortable));
        CK(hipHostMalloc((void **) &flag_host, 64 * sizeof(int32_t), hipHostMallocMapped | hipHostMallocPortable));
        CK(hipHostGetDevicePointer((void **) &remap_dev, remap_host, 0));
        CK(hipHostGetDevicePointer((void **) &lag_dev, lag_host, 0));
        CK(hipHostGetDevicePointer((void **) &flag_dev, flag_host, 0));
    }

    hipStream_t s;
    CK(hipStreamCreate(&s));
    // node kinds: 0 dense, 1 hostread, 2 dr
    std::vector<int> order;
    for (int i = 0; i < nodes; i++) {
        if (use_dr && (i % 5 == 0)) order.push_back(2);
        else if (use_read && (i % 7 == 3)) order.push_back(1);
        else order.push_back(0);
    }
    size_t hwords = hbytes / sizeof(uint64_t);
    auto launch_node = [&](int kind) {
        if (kind == 0) dense_kernel<<<256, 256, 0, s>>>(b, a, n, 120);
        else if (kind == 1) hostread_kernel<<<64, 256, 0, s>>>(halias, sink, hwords, 1);
        else dr_kernel<<<1, 64, 0, s>>>(ids_dev, drn, remap_dev, lag_dev, flag_dev, 1);
    };
    hipGraph_t graph = nullptr;
    hipGraphExec_t gexec = nullptr;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
    for (int kind : order) launch_node(kind);
    CK(hipStreamEndCapture(s, &graph));
    CK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    CK(hipGraphDestroy(graph));
    for (int i = 0; i < 20; i++) CK(hipGraphLaunch(gexec, s));
    CK(hipStreamSynchronize(s));

    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    printf("config nodes=%d use_dr=%d use_read=%d batches=%d reps=%d\n", nodes, (int)use_dr, (int)use_read, batches, reps);
    fflush(stdout);
    for (int b = 0; b < batches; b++) {
        CK(hipEventRecord(e0, s));
        for (int k = 0; k < reps; k++) CK(hipGraphLaunch(gexec, s));
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
        double wall = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        printf("batch=%d t=%.2f per_graph_ms=%.4f\n", b, wall, ms / reps);
        fflush(stdout);
    }
    return 0;
}
