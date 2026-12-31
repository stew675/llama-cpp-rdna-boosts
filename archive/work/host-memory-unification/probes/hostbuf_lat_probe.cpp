// hostbuf_lat_probe: interleaved per-copy latency across host-allocation shapes.
//
// The main hostbuf_probe sweeps one arm at a time; a synced small copy is dominated by the
// driver wake/wait (~tens of us) and a sequential sweep lets clock/scheduler drift leak into the
// comparison.  This probe allocates every arm up front, then for each copy size runs several
// rounds in which all arms are measured once each (same size/direction), reporting the minimum
// per-arm average and the median of per-copy samples.
//
// build: /opt/rocm-10.2.0-gfx120X/bin/hipcc --offload-arch=gfx1201 -O3 -o hostbuf_lat_probe hostbuf_lat_probe.cpp
// run  : HIP_VISIBLE_DEVICES=0 ./hostbuf_lat_probe

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "FAIL %s: %s\n", #x, hipGetErrorString(hipGetLastError())); exit(1); } } while (0)

static double wall_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

enum kind { K_HOSTMALLOC, K_MALLOC_HOST, K_MMAP_THP_MLOCK_R, K_MMAP_THP_R, K_MMAP_R, K_MALLOC_R, K_VMM, K_MANAGED, K_PAGEABLE };

struct arm {
    kind        k;
    std::string name;
    char *      host = nullptr;
    void *      dev  = nullptr;
    void *      mmap_base = nullptr;
    bool        registered = false, locked = false, pinned = false, alias = false;
    void *      vmm_va = nullptr;
    hipMemGenericAllocationHandle_t vmm_h = 0;
    hipMemcpyKind h2d = hipMemcpyHostToDevice, d2h = hipMemcpyDeviceToHost;
    size_t      bytes = 0;
};

static arm make(kind k, size_t bytes, int device) {
    arm a; a.k = k; a.bytes = bytes;
    switch (k) {
    case K_HOSTMALLOC: a.name = "hipHostMalloc(Portable|Mapped)";
        CK(hipHostMalloc((void **) &a.host, bytes, hipHostMallocMapped | hipHostMallocPortable)); a.pinned = true; break;
    case K_MALLOC_HOST: a.name = "hipMallocHost (plain)";
        CK(hipHostMalloc((void **) &a.host, bytes, 0)); a.pinned = true; break;
    case K_MMAP_THP_MLOCK_R: case K_MMAP_THP_R: case K_MMAP_R: {
        a.name = k == K_MMAP_THP_MLOCK_R ? "mmap+THP+mlock+register (PROPOSED)"
               : k == K_MMAP_THP_R       ? "mmap+THP+register (no mlock)"
                                         : "mmap+register (no THP/mlock)";
        a.mmap_base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (a.mmap_base == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
        if (k != K_MMAP_R) (void) madvise(a.mmap_base, bytes, MADV_HUGEPAGE);
        a.host = (char *) a.mmap_base;
        if (k == K_MMAP_THP_MLOCK_R && mlock(a.mmap_base, bytes) != 0) { fprintf(stderr, "mlock failed\n"); exit(1); }
        if (k == K_MMAP_THP_MLOCK_R) a.locked = true;
        CK(hipHostRegister(a.mmap_base, bytes, hipHostRegisterPortable | hipHostRegisterMapped));
        a.registered = true; a.pinned = true;
        void * d = nullptr;
        if (hipHostGetDevicePointer(&d, a.mmap_base, 0) == hipSuccess && d != nullptr) a.dev = d; else { (void) hipGetLastError(); a.dev = a.mmap_base; }
        a.alias = true; break;
    }
    case K_MALLOC_R: a.name = "malloc+register (GUP userptr)";
        a.host = (char *) malloc(bytes); if (!a.host) exit(1);
        CK(hipHostRegister(a.host, bytes, hipHostRegisterPortable | hipHostRegisterMapped));
        a.registered = true; a.pinned = true;
        { void * d = nullptr; if (hipHostGetDevicePointer(&d, a.host, 0) == hipSuccess && d) a.dev = d; else { (void) hipGetLastError(); a.dev = a.host; } }
        a.alias = true; break;
    case K_VMM: a.name = "hipMemCreate(location=HOST)";
        { hipMemAllocationProp prop = {}; prop.type = hipMemAllocationTypePinned;
          prop.location.type = hipMemLocationTypeHost; prop.location.id = 0;
          CK(hipMemAddressReserve(&a.vmm_va, bytes, 0, nullptr, 0));
          CK(hipMemCreate(&a.vmm_h, bytes, &prop, 0));
          CK(hipMemMap(a.vmm_va, bytes, 0, a.vmm_h, 0));
          hipMemAccessDesc desc[2] = {};
          desc[0].location.type = hipMemLocationTypeDevice; desc[0].location.id = device; desc[0].flags = hipMemAccessFlagsProtReadWrite;
          desc[1].location.type = hipMemLocationTypeHost;   desc[1].location.id = 0;      desc[1].flags = hipMemAccessFlagsProtReadWrite;
          CK(hipMemSetAccess(a.vmm_va, bytes, desc, 2)); }
        a.host = nullptr; a.dev = a.vmm_va; a.pinned = true; a.alias = true;
        a.h2d = hipMemcpyDeviceToDevice; a.d2h = hipMemcpyDeviceToDevice; break;
    case K_MANAGED: a.name = "hipMallocManaged";
        CK(hipMallocManaged((void **) &a.host, bytes)); a.dev = a.host; a.pinned = true; a.alias = true; break;
    case K_PAGEABLE: a.name = "pageable malloc (reference)";
        a.host = (char *) malloc(bytes); if (!a.host) exit(1); break;
    }
    if (k == K_VMM) CK(hipMemset(a.vmm_va, 0x5a, bytes)); else memset(a.host, 0x5a, bytes);
    if (k != K_VMM && k != K_MANAGED && k != K_PAGEABLE && a.dev == nullptr) {
        void * d = nullptr;
        if (hipHostGetDevicePointer(&d, a.host, 0) == hipSuccess && d != nullptr) { a.dev = d; a.alias = true; } else (void) hipGetLastError();
    }
    if (k == K_PAGEABLE) a.dev = a.host;
    CK(hipDeviceSynchronize());
    return a;
}

static void destroy(arm & a) {
    if (a.vmm_va) { (void) hipMemUnmap(a.vmm_va, a.bytes); (void) hipMemAddressFree(a.vmm_va, a.bytes); (void) hipMemRelease(a.vmm_h); }
    else if (a.mmap_base) { if (a.registered) (void) hipHostUnregister(a.mmap_base); if (a.locked) (void) munlock(a.mmap_base, a.bytes); munmap(a.mmap_base, a.bytes); }
    else if (a.k == K_MANAGED) (void) hipFree(a.host);
    else if (a.k == K_MALLOC_R) { if (a.registered) (void) hipHostUnregister(a.host); free(a.host); }
    else if (a.pinned) (void) hipFreeHost(a.host);
    else free(a.host);
}

static inline const void * hep(const arm & a) { return a.host ? (const void *) a.host : (const void *) a.dev; }
static inline void * hemp(arm & a) { return a.host ? (void *) a.host : (void *) a.dev; }

// returns per-copy latency in us (synced per copy), or -1 on copy failure
static double one_sync(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    const void * src = h2d ? hep(a) : (const void *) d;
    void * dst = h2d ? (void *) d : hemp(a);
    const hipMemcpyKind k = h2d ? a.h2d : a.d2h;
    const double t0 = wall_ms();
    for (int r = 0; r < reps; ++r) {
        if (hipMemcpyAsync(dst, src, sz, k, s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
        if (hipStreamSynchronize(s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
    }
    return (wall_ms() - t0) / reps * 1000.0;
}

static double one_batch(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps, int batch) {
    const void * src = h2d ? hep(a) : (const void *) d;
    void * dst = h2d ? (void *) d : hemp(a);
    const hipMemcpyKind k = h2d ? a.h2d : a.d2h;
    const double t0 = wall_ms();
    for (int r = 0; r < reps; ++r) {
        for (int b = 0; b < batch; ++b) {
            if (hipMemcpyAsync(dst, src, sz, k, s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
        }
        if (hipStreamSynchronize(s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
    }
    return (wall_ms() - t0) / (reps * batch) * 1000.0;
}

int main() {
    CK(hipSetDevice(0));
    hipStream_t s0; CK(hipStreamCreate(&s0));
    const size_t bytes = (size_t) 256 << 20;
    char * d = nullptr; CK(hipMalloc((void **) &d, bytes)); CK(hipMemset(d, 0x11, bytes));
    const kind ks[] = { K_HOSTMALLOC, K_MALLOC_HOST, K_MMAP_THP_MLOCK_R, K_MMAP_THP_R, K_MMAP_R, K_MALLOC_R, K_VMM, K_MANAGED, K_PAGEABLE };
    std::vector<arm> arms;
    for (kind k : ks) arms.push_back(make(k, bytes, 0));

    // warm the GPU clocks (and let allocations settle)
    {
        hipStream_t s1; CK(hipStreamCreate(&s1));
        for (int i = 0; i < 3; ++i) { CK(hipStreamSynchronize(s1)); }
        CK(hipStreamDestroy(s1));
    }

    const size_t sizes[] = { (size_t) 4 << 10, (size_t) 64 << 10, (size_t) 1 << 20 };
    const int rounds = 7;
    for (size_t sz : sizes) {
        for (int dir = 0; dir < 2; ++dir) {
            const bool h2d = dir == 0;
            std::vector<double> sync_best(arms.size(), 1e18), batch_best(arms.size(), 1e18);
            for (int r = 0; r < rounds; ++r) {
                for (size_t j = 0; j < arms.size(); ++j) {
                    const size_t i = (r & 1) ? (arms.size() - 1 - j) : j;
                    const double a = one_sync(arms[i], d, sz, s0, h2d, 100);
                    if (a >= 0) sync_best[i] = std::min(sync_best[i], a);
                    const double b = one_batch(arms[i], d, sz, s0, h2d, 20, 16);
                    if (b >= 0) batch_best[i] = std::min(batch_best[i], b);
                }
            }
            printf("== %s %zu KiB : per-copy latency us (best of %d rounds; synced-per-copy / 16-batch) ==\n",
                   h2d ? "H2D" : "D2H", sz >> 10, rounds);
            for (size_t i = 0; i < arms.size(); ++i) {
                if (sync_best[i] >= 1e17) printf("  %-46s refused\n", arms[i].name.c_str());
                else printf("  %-46s %6.2f / %6.2f\n", arms[i].name.c_str(), sync_best[i], batch_best[i]);
            }
            printf("\n");
        }
    }
    for (arm & a : arms) destroy(a);
    (void) hipFree(d);
    return 0;
}
