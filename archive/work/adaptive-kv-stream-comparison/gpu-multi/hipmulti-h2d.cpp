// hipmulti-h2d: per-device H2D ceiling, ALONE and CONTENDED (the mirror's own shape: mmap+THP+hipHostRegister).
//
// Why: the KV stage's fill is an H2D copy from a pinned host mirror, one copy stream per device.  On this box the
// 3-device layer-split census reports device 1 filling at ~14 GB/s while devices 0 and 2 read ~24-28 GB/s, so
// "is card 1 on a weaker path" and "is the host read side a shared budget" have to be separated before any
// weight split (a -ts ratio) can be justified.
//
//   hipcc --offload-arch=gfx1201 -O3 -o hipmulti-h2d hipmulti-h2d.cpp && ./hipmulti-h2d
//
// Each configuration runs one thread per device, each doing the same 112 MiB H2D copies back to back on its own
// stream; the rate is bytes/event-time per device, so an aggregate below the sum of the "alone" rows is a shared
// budget and a device below its own "alone" row is contention.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/mman.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "FAIL %s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static const size_t kBytes  = 112ull << 20;   // one fill
static const int    kIters  = 40;

struct res_t { int dev; double gbps; double ms; };

static void run_one(res_t * out) {
    const int dev = out->dev;
    CK(hipSetDevice(dev));

    void * host = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host == MAP_FAILED) { perror("mmap"); exit(1); }
    memset(host, 0x5a, kBytes);
    madvise(host, kBytes, MADV_HUGEPAGE);
    CK(hipHostRegister(host, kBytes, hipHostRegisterDefault));

    void * dev_p = nullptr;
    CK(hipMalloc(&dev_p, kBytes));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));

    // warm (registration and first-touch are one-off)
    CK(hipMemcpyAsync(dev_p, host, kBytes, hipMemcpyHostToDevice, s));
    CK(hipStreamSynchronize(s));

    CK(hipEventRecord(e0, s));
    for (int i = 0; i < kIters; ++i) {
        CK(hipMemcpyAsync(dev_p, host, kBytes, hipMemcpyHostToDevice, s));
    }
    CK(hipEventRecord(e1, s));
    CK(hipEventSynchronize(e1));
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, e0, e1));

    out->ms   = ms;
    out->gbps = (double) kBytes * kIters / ((double) ms * 1e6);

    hipEventDestroy(e0); hipEventDestroy(e1); hipStreamDestroy(s);
    hipFree(dev_p);
    hipHostUnregister(host);
    munmap(host, kBytes);
}

static void run_set(const char * label, const std::vector<int> & devs) {
    std::vector<res_t> res(devs.size());
    std::vector<std::thread> th;
    for (size_t i = 0; i < devs.size(); ++i) {
        res[i] = { devs[i], 0.0, 0.0 };
    }
    for (size_t i = 0; i < devs.size(); ++i) {
        th.emplace_back([&res, i] { run_one(&res[i]); });
    }
    for (auto & t : th) { t.join(); }
    double sum = 0.0;
    printf("%-16s", label);
    for (auto & r : res) {
        printf("  dev%d %6.1f GB/s", r.dev, r.gbps);
        sum += r.gbps;
    }
    printf("   | aggregate %6.1f GB/s\n", sum);
    fflush(stdout);
}

int main() {
    int n = 0;
    CK(hipGetDeviceCount(&n));
    printf("hipmulti-h2d: %d device(s), %zu MiB per copy, %d copies each\n\n", n, kBytes >> 20, kIters);

    run_set("0",        { 0 });
    run_set("1",        { 1 });
    run_set("2",        { 2 });
    run_set("0+1",      { 0, 1 });
    run_set("0+2",      { 0, 2 });
    run_set("0+1+2",    { 0, 1, 2 });
    run_set("0+1+2 (2)", { 0, 1, 2 });
    run_set("0",        { 0 });   // re-run alone, after contention: is the ceiling stable?
    return 0;
}
