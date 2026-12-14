// Standalone check of the GPU<->CPU doorbell inside a REPLAYED HIP graph.
// GPU: post kernel (seq = ++dev_seq, write payload, fence, store req) -> wait kernel (spin on done) -> consume.
// CPU: dispatcher thread spins on req, writes result, stores done.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct chan {
    uint32_t req;      // GPU -> CPU
    uint32_t job;
    float    payload;
    uint32_t pad0[13];
    uint32_t done;     // CPU -> GPU (own cache line)
    float    result;
    uint32_t pad1[14];
};

__global__ void k_post(chan * c, uint32_t * dev_seq, const float * src, int job) {
    const uint32_t s = ++*dev_seq;
    c->job     = job;
    c->payload = *src;
    __threadfence_system();
    __hip_atomic_store(&c->req, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_wait(chan * c, const uint32_t * dev_seq, float * dst, uint32_t * err) {
    const uint32_t s = *dev_seq;
    long long n = 0;
    while (__hip_atomic_load(&c->done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != s) {
        if (++n > (1ll << 26)) { *err = s; return; }
        __builtin_amdgcn_s_sleep(1);
    }
    *dst = __hip_atomic_load(&c->result, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_step(float * x) { *x = *x + 1.0f; }

int main(int argc, char ** argv) {
    const int n_jobs = argc > 1 ? atoi(argv[1]) : 108;   // ~36 layers x 3 routed ops
    const int n_rep  = argc > 2 ? atoi(argv[2]) : 200;

    chan * c;
    CK(hipHostMalloc((void **) &c, sizeof(chan), hipHostMallocCoherent | hipHostMallocMapped));
    memset(c, 0, sizeof(chan));
    uint32_t * dev_seq, * err; float * x;
    CK(hipMalloc(&dev_seq, 4)); CK(hipMemset(dev_seq, 0, 4));
    CK(hipMalloc(&err, 4));     CK(hipMemset(err, 0, 4));
    CK(hipMalloc(&x, 4));       CK(hipMemset(x, 0, 4));

    std::atomic<bool> stop{false};
    std::atomic<long> served{0};
    std::thread cpu([&] {
        auto * req  = reinterpret_cast<std::atomic<uint32_t> *>(&c->req);
        auto * done = reinterpret_cast<std::atomic<uint32_t> *>(&c->done);
        uint32_t last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const uint32_t s = req->load(std::memory_order_acquire);
            if (s == last) { __builtin_ia32_pause(); continue; }
            c->result = c->payload * 2.0f + (float) c->job;   // the "expert compute"
            done->store(s, std::memory_order_release);
            last = s;
            served++;
        }
    });

    hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
    for (int j = 0; j < n_jobs; j++) {
        k_step<<<1, 1, 0, st>>>(x);                 // "GPU attention"
        k_post<<<1, 1, 0, st>>>(c, dev_seq, x, j);
        k_wait<<<1, 1, 0, st>>>(c, dev_seq, x, err);
    }
    CK(hipStreamEndCapture(st, &g));
    CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    // reference: x_{k+1} = 2*(x_k + 1) + j  (float, exact for small values is not needed: compare to host sim)
    double launch_us = 0, total_us = 0;
    for (int r = 0; r < n_rep; r++) {
        CK(hipMemsetAsync(x, 0, 4, st));
        auto t0 = std::chrono::steady_clock::now();
        CK(hipGraphLaunch(ge, st));
        auto t1 = std::chrono::steady_clock::now();
        CK(hipStreamSynchronize(st));
        auto t2 = std::chrono::steady_clock::now();
        launch_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        total_us  += std::chrono::duration<double, std::micro>(t2 - t0).count();
        float got; CK(hipMemcpy(&got, x, 4, hipMemcpyDeviceToHost));
        float ref = 0; for (int j = 0; j < n_jobs; j++) { ref = (ref + 1.0f) * 2.0f + (float) j; }
        uint32_t e; CK(hipMemcpy(&e, err, 4, hipMemcpyDeviceToHost));
        if (e != 0 || got != ref) { printf("FAIL rep %d: got %g ref %g err seq %u\n", r, got, ref, e); return 1; }
    }
    stop = true; cpu.join();
    printf("OK: %d reps x %d jobs, served %ld; graph launch call %.1f us, per graph %.1f us, per job round trip %.2f us\n",
           n_rep, n_jobs, served.load(), launch_us / n_rep, total_us / n_rep, total_us / n_rep / n_jobs);
    return 0;
}
