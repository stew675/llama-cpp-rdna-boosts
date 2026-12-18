// Minimal HIP graph replay repro for archive/work/issue-556-mmproj-speed (step 2).
//
// Replays a captured graph of ~30 decode-sized kernels (dense + host-alias reads, the
// MoE cold path's shape) thousands of times at a given internal/external VRAM ballast,
// and compares graph replay against direct kernel launches.  Answers whether the
// mode-A replay slowdown exists outside llama.cpp and whether it is tied to capture-time
// or replay-time free VRAM.
//
// Build:
//   /opt/rocm-10.2.0-gfx120X/bin/hipcc -O2 --offload-arch=gfx1201 \
//       -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -o /tmp/hipgraph_repro hipgraph_repro.cpp
// Run:
//   HIP_VISIBLE_DEVICES=0 /tmp/hipgraph_repro [ballast_mb] [reps] [nodes] [mode]
//   mode: graph (default) | direct | both
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <unistd.h>
#include <time.h>
static double cpu_s(){ struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void dense_kernel(float * __restrict__ out, const float * __restrict__ in, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    for (int k = 0; k < iters; ++k) v = v * 1.000001f + 0.000001f;
    out[i] = v;
}

// host-alias read: each thread reads 4 words from pinned mapped host memory at a scattered
// stride (like the in-place cold expert read over PCIe)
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

struct buf_t { float * a; float * b; int n; };

static void run_direct(const std::vector<int> & order, buf_t & d, const uint64_t * halias,
                       uint64_t * sink, size_t hwords, hipStream_t s) {
    for (int kind : order) {
        if (kind == 0) dense_kernel<<<256, 256, 0, s>>>(d.b, d.a, d.n, 120);
        else           hostread_kernel<<<64, 256, 0, s>>>(halias, sink, hwords, 1);
    }
}

int main(int argc, char ** argv) {
    int    ballast_mb = argc > 1 ? atoi(argv[1]) : 0;
    int    reps       = argc > 2 ? atoi(argv[2]) : 5000;
    int    nodes      = argc > 3 ? atoi(argv[3]) : 30;
    const char * mode = argc > 4 ? argv[4] : "graph";
    int    full_inst  = argc > 5 ? atoi(argv[5]) : 0; // instantiate before ballast if 1
    int    warmup_mb  = argc > 6 ? atoi(argv[6]) : 0; // ballast during instantiate, freed before replay

    HIP_VISIBLE_DEVICES_CHECK:;

    // pinned mapped host buffer (2 MiB), page-touched
    size_t hbytes = 2ull << 20;
    uint64_t * hbuf = nullptr;
    CK(hipHostMalloc((void **) &hbuf, hbytes, hipHostMallocMapped | hipHostMallocPortable));
    memset(hbuf, 0x5a, hbytes);
    for (size_t i = 0; i < hbytes / sizeof(uint64_t); i++) hbuf[i] = i * 2654435761ull;
    uint64_t * halias = nullptr;
    CK(hipHostGetDevicePointer((void **) &halias, hbuf, 0));

    int n = 1 << 18;
    float * a = nullptr, * b = nullptr;
    uint64_t * sink = nullptr;
    CK(hipMalloc(&a, (size_t) n * sizeof(float)));
    CK(hipMalloc(&b, (size_t) n * sizeof(float)));
    CK(hipMalloc(&sink, 256 * sizeof(uint64_t)));
    CK(hipMemset(a, 0, (size_t) n * sizeof(float)));

    hipStream_t s;
    CK(hipStreamCreate(&s));

    // 30 nodes: every 15th is a host-alias read, the rest dense
    std::vector<int> order;
    for (int i = 0; i < nodes; i++) order.push_back((i % 15 == 7) ? 1 : 0);
    buf_t d{a, b, n};
    size_t hwords = hbytes / sizeof(uint64_t);

    // ballast to hold during instantiate (if warmup_mb) then free before replay
    void * wballast = nullptr;
    if (warmup_mb > 0) {
        CK(hipMalloc(&wballast, (size_t) warmup_mb << 20));
        CK(hipMemset(wballast, 1, (size_t) warmup_mb << 20));
        CK(hipDeviceSynchronize());
    }

    hipGraph_t graph = nullptr;
    hipGraphExec_t gexec = nullptr;
    if (strcmp(mode, "direct") != 0) {
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        run_direct(order, d, halias, sink, hwords, s);
        CK(hipStreamEndCapture(s, &graph));
        CK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CK(hipGraphDestroy(graph));
    }
    if (wballast) { CK(hipFree(wballast)); CK(hipDeviceSynchronize()); }

    void * ballast = nullptr;
    if (ballast_mb > 0) {
        CK(hipMalloc(&ballast, (size_t) ballast_mb << 20));
        CK(hipMemset(ballast, 1, (size_t) ballast_mb << 20));
        CK(hipDeviceSynchronize());
    }

    if (const char * ps = getenv("PRE_SLEEP_S")) { int sec = atoi(ps); if (sec > 0) sleep((unsigned) sec); }
    // warmup
    for (int k = 0; k < 50; k++) {
        if (gexec) CK(hipGraphLaunch(gexec, s));
        else run_direct(order, d, halias, sink, hwords, s);
    }
    CK(hipStreamSynchronize(s));

    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    const double c0 = cpu_s();
    CK(hipEventRecord(e0, s));
    for (int k = 0; k < reps; k++) {
        if (gexec) CK(hipGraphLaunch(gexec, s));
        else run_direct(order, d, halias, sink, hwords, s);
    }
    CK(hipEventRecord(e1, s));
    CK(hipEventSynchronize(e1));
    const double c1 = cpu_s();
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, e0, e1));
    printf("  cpu_us_per_iter=%.2f (total %.1f ms)\n", (c1-c0)*1e6/reps, (c1-c0)*1e3);

    // host wall of ONE hipGraphLaunch on an idle stream
    CK(hipStreamSynchronize(s));
    {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        if (gexec) CK(hipGraphLaunch(gexec, s));
        else run_direct(order, d, halias, sink, hwords, s);
        clock_gettime(CLOCK_MONOTONIC, &b);
        double wall_us = (b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3;
        CK(hipStreamSynchronize(s));
        printf("  one_launch_host_wall_us=%.1f\n", wall_us);
    }
    // also time a single replay several times to get median-like distribution
    std::vector<float> one;
    for (int k = 0; k < 200; k++) {
        CK(hipEventRecord(e0, s));
        if (gexec) CK(hipGraphLaunch(gexec, s));
        else run_direct(order, d, halias, sink, hwords, s);
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        float t = 0; CK(hipEventElapsedTime(&t, e0, e1));
        one.push_back(t);
    }
    float sum1 = 0; for (float x : one) sum1 += x;
    printf("ballast=%dMb reps=%d nodes=%d mode=%s gexec=%p: total=%.2fms  per_graph=%.4fms  single_mean=%.4fms\n",
           ballast_mb, reps, nodes, gexec ? "graph" : "direct", (void *) gexec,
           ms, ms / reps, sum1 / one.size());
    return 0;
}
