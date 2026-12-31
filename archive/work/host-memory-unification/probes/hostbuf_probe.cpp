// hostbuf_probe: is the proposed unified host-allocation shape (anonymous mmap + MADV_HUGEPAGE +
// mlock + hipHostRegister(Portable|Mapped)) actually the fastest host backing for H2D and D2H, in
// BOTH bandwidth and latency, alone and concurrently with compute?
//
// wip/host-memory-unification U0 (verification).  This is an extension of the older
// archive/work/adaptive-kv-stream-comparison/probes/allocprobe.cpp (H2D + in-place read only) and
// concprobe.cpp (H2D contention) to cover:
//   * BOTH directions: H2D and D2H
//   * BOTH regimes: bulk bandwidth (256/16/1 MiB) and per-copy latency (4/64 KiB, synced per copy,
//     plus 16-copy batches with one sync)
//   * concurrency with a compute kernel in both directions (copy-time-under-load + overlap verdict)
//   * allocation cost (alloc / pin / touch / free of 256 MiB) — hipHostMalloc's 2.2 s + 1.1 s
//     load-time cost is part of the choice
//
// build: /opt/rocm-10.2.0-gfx120X/bin/hipcc --offload-arch=gfx1201 -O3 -o hostbuf_probe hostbuf_probe.cpp
// run  : HIP_VISIBLE_DEVICES=0 ./hostbuf_probe

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/mman.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "FAIL %s: %s\n", #x, hipGetErrorString(hipGetLastError())); exit(1); } } while (0)

static double wall_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

__global__ void read_probe(const uint4 * __restrict__ p, size_t n, unsigned * sink) {
    size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    const size_t st = (size_t) gridDim.x*blockDim.x;
    unsigned acc = 0;
    for (; i < n; i += st) { const uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) { *sink = acc; }
}

__global__ void burn_probe(float * __restrict__ dst, int iters) {
    float a = (float) (threadIdx.x + 1) * 1e-7f;
    float b = 1.0000001f;
    for (int i = 0; i < iters; ++i) { a = fmaf(a, b, 1e-7f); }
    if (a == -1.0f) { dst[threadIdx.x] = a; }
}

enum arm_kind {
    ARM_HOSTMALLOC,       // hipHostMalloc(Portable|Mapped) — the driver's pinned pool
    ARM_MALLOC_HOST,      // hipMallocHost plain (driver pool without mapped flag)
    ARM_MMAP_THP_MLOCK_R, // proposed: anon mmap + THP + mlock + hipHostRegister(Portable|Mapped)
    ARM_MMAP_THP_R,       // no mlock (isolates the mlock)
    ARM_MMAP_R,           // no THP, no mlock (isolates THP)
    ARM_MALLOC_R,         // malloc + hipHostRegister (GUP userptr, no THP/mlock)
    ARM_VMM_HOST,         // hipMemCreate(location=HOST) — the KV spill's shape
    ARM_MANAGED,          // hipMallocManaged (UM)
    ARM_PAGEABLE,         // malloc (the CPU buft / reference)
};

struct arm {
    std::string     name;
    arm_kind        kind    = ARM_PAGEABLE;
    char *          host    = nullptr;   // host-visible pointer (host fill / host-side copy endpoint)
    void *          dev     = nullptr;   // device-visible pointer (device read / VMM endpoint)
    size_t          bytes   = 0;
    bool            pinned  = false;
    bool            device_alias = false;
    hipMemcpyKind   h2d_kind = hipMemcpyHostToDevice;
    hipMemcpyKind   d2h_kind = hipMemcpyDeviceToHost;
    void *          mmap_base = nullptr;
    bool            registered = false;
    bool            locked = false;
    void *          vmm_va   = nullptr;
    hipMemGenericAllocationHandle_t vmm_handle = 0;
    double          alloc_ms = 0, pin_ms = 0, touch_ms = 0, free_ms = 0;
};

// sum AnonHugePages (kB) for mappings that fall inside [addr, addr+len) from /proc/self/smaps
static size_t anon_huge_kb_for(const void * addr, size_t len) {
    std::ifstream f("/proc/self/smaps");
    if (!f) return 0;
    std::string line;
    uintptr_t lo = (uintptr_t) addr, hi = lo + len;
    bool in = false;
    size_t kb = 0;
    while (std::getline(f, line)) {
        unsigned long long hs = 0, he = 0;
        if (line.size() > 1 && line.find(' ') != std::string::npos &&
            sscanf(line.c_str(), "%llx-%llx", &hs, &he) == 2) {
            // mapping header: "start-end perms ..."
            in = ((uintptr_t) hs >= lo && (uintptr_t) he <= hi) || ((uintptr_t) hs >= lo && (uintptr_t) hs < hi);
        } else if (in && line.compare(0, 14, "AnonHugePages:") == 0) {
            long v = 0;
            if (sscanf(line.c_str(), "AnonHugePages: %ld", &v) == 1) kb += (size_t) v;
        }
    }
    return kb;
}

static bool make_arm(arm & a, arm_kind kind, size_t bytes, int device) {
    a.kind = kind; a.bytes = bytes;
    const double t0 = wall_ms();
    void * mmap_base = nullptr;
    void * vmm_va = nullptr;
    void * reg_ptr = nullptr;

    switch (kind) {
        case ARM_HOSTMALLOC: {
            a.name = "hipHostMalloc(Portable|Mapped)";
            CK(hipHostMalloc((void **) &a.host, bytes, hipHostMallocMapped | hipHostMallocPortable));
            a.pinned = true;
            break;
        }
        case ARM_MALLOC_HOST: {
            a.name = "hipMallocHost (plain)";
            CK(hipHostMalloc((void **) &a.host, bytes, 0));
            a.pinned = true;
            break;
        }
        case ARM_MMAP_THP_MLOCK_R:
        case ARM_MMAP_THP_R:
        case ARM_MMAP_R: {
            a.name = kind == ARM_MMAP_THP_MLOCK_R ? "mmap+THP+mlock+register (PROPOSED)"
                   : kind == ARM_MMAP_THP_R       ? "mmap+THP+register (no mlock)"
                                                  : "mmap+register (no THP/mlock)";
            mmap_base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mmap_base == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); return false; }
            a.mmap_base = mmap_base;
            if (kind != ARM_MMAP_R) (void) madvise(mmap_base, bytes, MADV_HUGEPAGE);
            a.host = (char *) mmap_base;
            reg_ptr = mmap_base;
            break;
        }
        case ARM_MALLOC_R: {
            a.name = "malloc+register (GUP userptr, no THP/mlock)";
            a.host = (char *) malloc(bytes);
            if (a.host == nullptr) return false;
            reg_ptr = a.host;
            break;
        }
        case ARM_VMM_HOST: {
            a.name = "hipMemCreate(location=HOST) (KV spill)";
            hipMemAllocationProp prop = {};
            prop.type          = hipMemAllocationTypePinned;
            prop.location.type = hipMemLocationTypeHost;
            prop.location.id   = 0;
            CK(hipMemAddressReserve(&vmm_va, bytes, 0, nullptr, 0));
            CK(hipMemCreate(&a.vmm_handle, bytes, &prop, 0));
            CK(hipMemMap(vmm_va, bytes, 0, a.vmm_handle, 0));
            hipMemAccessDesc desc[2] = {};
            desc[0].location.type = hipMemLocationTypeDevice;
            desc[0].location.id   = device;
            desc[0].flags         = hipMemAccessFlagsProtReadWrite;
            desc[1].location.type = hipMemLocationTypeHost;
            desc[1].location.id   = 0;
            desc[1].flags         = hipMemAccessFlagsProtReadWrite;
            CK(hipMemSetAccess(vmm_va, bytes, desc, 2));
            a.vmm_va = vmm_va;
            a.host   = nullptr;
            a.dev    = vmm_va;
            a.pinned = true;
            a.device_alias = true;
            a.h2d_kind = hipMemcpyDeviceToDevice;
            a.d2h_kind = hipMemcpyDeviceToDevice;
            break;
        }
        case ARM_MANAGED: {
            a.name = "hipMallocManaged";
            CK(hipMallocManaged((void **) &a.host, bytes));
            a.dev = a.host;
            a.pinned = true;
            a.device_alias = true;
            break;
        }
        case ARM_PAGEABLE: {
            a.name = "pageable malloc (reference)";
            a.host = (char *) malloc(bytes);
            if (a.host == nullptr) return false;
            break;
        }
    }
    a.alloc_ms = wall_ms() - t0;

    // pin / register phase (separate from alloc so load-time cost is visible)
    const double t1 = wall_ms();
    if (reg_ptr != nullptr) {
        if ((kind == ARM_MMAP_THP_MLOCK_R || kind == ARM_MMAP_THP_R) && mlock(reg_ptr, bytes) != 0) {
            fprintf(stderr, "mlock(%zu) failed\n", bytes);
            return false;
        }
        if (kind == ARM_MMAP_THP_MLOCK_R) a.locked = true;
        if (hipHostRegister(reg_ptr, bytes, hipHostRegisterPortable | hipHostRegisterMapped) != hipSuccess) {
            fprintf(stderr, "hipHostRegister failed\n");
            (void) hipGetLastError();
            return false;
        }
        a.registered = true;
        a.pinned = true;
        void * d = nullptr;
        if (hipHostGetDevicePointer(&d, reg_ptr, 0) == hipSuccess && d != nullptr) {
            a.dev = d;
        } else {
            (void) hipGetLastError();
            a.dev = reg_ptr;
        }
        a.device_alias = true;
    }
    a.pin_ms = wall_ms() - t1;

    // touch phase: write every page (the loader/ring does this with real data; an untouched mapping
    // would charge page-fault cost to the first copy instead of here)
    const double t2 = wall_ms();
    if (kind == ARM_VMM_HOST) {
        CK(hipMemset(a.vmm_va, 0x5a, bytes));
    } else {
        memset(a.host, 0x5a, bytes);
    }
    a.touch_ms = wall_ms() - t2;

    // device alias for host-addressable arms (for the in-place kernel read)
    if (kind != ARM_VMM_HOST && kind != ARM_MANAGED && kind != ARM_PAGEABLE && a.dev == nullptr) {
        void * d = nullptr;
        if (hipHostGetDevicePointer(&d, a.host, 0) == hipSuccess && d != nullptr) {
            a.dev = d;
            a.device_alias = true;
        } else {
            (void) hipGetLastError();
        }
    }
    if (kind == ARM_PAGEABLE) a.dev = a.host;
    return true;
}

static void free_arm(arm & a) {
    const double t0 = wall_ms();
    if (a.vmm_va != nullptr) {
        (void) hipMemUnmap(a.vmm_va, a.bytes);
        (void) hipMemAddressFree(a.vmm_va, a.bytes);
        if (a.vmm_handle) (void) hipMemRelease(a.vmm_handle);
    } else if (a.mmap_base != nullptr) {
        if (a.registered) (void) hipHostUnregister(a.mmap_base);
        if (a.locked) (void) munlock(a.mmap_base, a.bytes);
        munmap(a.mmap_base, a.bytes);
    } else if (a.kind == ARM_MANAGED) {
        (void) hipFree(a.host);
    } else if (a.kind == ARM_MALLOC_R) {
        if (a.registered) (void) hipHostUnregister(a.host);
        free(a.host);
    } else if (a.pinned) {
        (void) hipFreeHost(a.host);
    } else {
        free(a.host);
    }
    a.free_ms = wall_ms() - t0;
}

// VMM host mappings and managed memory have no separately-dereferenceable host pointer; the
// endpoint used by the copy is `dev` in both cases (VMM uses DeviceToDevice, managed is portable).
static inline const void * host_ep(const arm & a) { return a.host != nullptr ? (const void *) a.host : (const void *) a.dev; }
static inline void *       host_ep_mut(arm & a)   { return a.host != nullptr ? (void *) a.host : (void *) a.dev; }

static double dir_copy_ms(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, bool * ok = nullptr) {
    const void * src = h2d ? host_ep(a) : (const void *) d;
    void *       dst = h2d ? (void *) d : host_ep_mut(a);
    const hipMemcpyKind k = h2d ? a.h2d_kind : a.d2h_kind;
    const double t = wall_ms();
    hipError_t e = hipMemcpyAsync(dst, src, sz, k, s);
    if (e != hipSuccess) { (void) hipGetLastError(); if (ok) *ok = false; return -1.0; }
    e = hipStreamSynchronize(s);
    if (e != hipSuccess) { (void) hipGetLastError(); if (ok) *ok = false; return -1.0; }
    if (ok) *ok = true;
    return wall_ms() - t;
}

// mean of `reps` timed copies (one warm copy first)
static double bw_gbps(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    bool ok = false;
    (void) dir_copy_ms(a, d, sz, s, h2d, &ok);
    if (!ok) return -1.0;
    double best = 1e18;
    for (int r = 0; r < reps; ++r) {
        const double v = dir_copy_ms(a, d, sz, s, h2d, &ok);
        if (!ok) return -1.0;
        best = std::min(best, v);
    }
    if (best <= 0) best = 1e-9;
    return (double) sz / 1e9 / (best * 1e-3);
}

// per-copy latency (us): sync after EVERY copy
static double lat_sync_us(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    bool ok = false;
    (void) dir_copy_ms(a, d, sz, s, h2d, &ok);
    if (!ok) return -1.0;
    const double t = wall_ms();
    for (int r = 0; r < reps; ++r) {
        const double v = dir_copy_ms(a, d, sz, s, h2d, &ok);
        if (!ok) return -1.0;
        (void) v;
    }
    return (wall_ms() - t) / reps * 1000.0;
}

// batched latency (us per copy): 16 copies enqueued, ONE sync at the end
static double lat_batch_us(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    const int batch = 16;
    const void * src = h2d ? host_ep(a) : (const void *) d;
    void *       dst = h2d ? (void *) d : host_ep_mut(a);
    const hipMemcpyKind k = h2d ? a.h2d_kind : a.d2h_kind;
    bool ok = false;
    (void) dir_copy_ms(a, d, sz, s, h2d, &ok);
    if (!ok) return -1.0;
    const double t = wall_ms();
    for (int r = 0; r < reps; ++r) {
        for (int b = 0; b < batch; ++b) {
            if (hipMemcpyAsync(dst, src, sz, k, s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
        }
        if (hipStreamSynchronize(s) != hipSuccess) { (void) hipGetLastError(); return -1.0; }
    }
    return (wall_ms() - t) / (reps * batch) * 1000.0;
}

static double lat_sync_best_us(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    double best = 1e18;
    for (int round = 0; round < 3; ++round) {
        const double v = lat_sync_us(a, d, sz, s, h2d, reps);
        if (v < 0) return -1.0;
        best = std::min(best, v);
    }
    return best;
}
static double lat_batch_best_us(arm & a, void * d, size_t sz, hipStream_t s, bool h2d, int reps) {
    double best = 1e18;
    for (int round = 0; round < 3; ++round) {
        const double v = lat_batch_us(a, d, sz, s, h2d, reps);
        if (v < 0) return -1.0;
        best = std::min(best, v);
    }
    return best;
}

int main(int argc, char ** argv) {
    size_t mib = 256;
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) mib = (size_t) atoi(argv[++i]);
        if (!strcmp(argv[i], "-r") && i + 1 < argc) reps = atoi(argv[++i]);
    }
    const int device = 0;
    CK(hipSetDevice(device));
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, device));
    printf("device %d: %s (%s), L2 %.1f MiB, mib=%zu reps=%d\n", device, prop.name,
           prop.gcnArchName, prop.l2CacheSize / 1048576.0, mib, reps);
    printf("transparent_hugepage: ");
    { std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled"); std::string l; std::getline(f, l); printf("%s\n", l.c_str()); }
    printf("\n");

    hipStream_t s0, s1;
    CK(hipStreamCreate(&s0));
    CK(hipStreamCreate(&s1));
    unsigned * sink = nullptr;
    CK(hipMalloc((void **) &sink, 1024));
    float * scratch = nullptr;
    CK(hipMalloc((void **) &scratch, 65536));

    const size_t bytes = mib << 20;
    char * d = nullptr;
    CK(hipMalloc((void **) &d, bytes));
    CK(hipMemset(d, 0x11, bytes));
    CK(hipDeviceSynchronize());

    const arm_kind kinds[] = {
        ARM_HOSTMALLOC, ARM_MALLOC_HOST, ARM_MMAP_THP_MLOCK_R, ARM_MMAP_THP_R,
        ARM_MMAP_R, ARM_MALLOC_R, ARM_VMM_HOST, ARM_MANAGED, ARM_PAGEABLE,
    };

    printf("== 1. allocation cost, %zu MiB (ms) ==\n", mib);
    printf("%-46s %9s %9s %9s %9s %9s\n", "arm", "alloc", "pin/reg", "touch", "free", "THP kB");
    for (arm_kind k : kinds) {
        arm a;
        if (!make_arm(a, k, bytes, device)) { printf("%-46s FAILED\n", a.name.c_str()); continue; }
        const size_t thp = (a.host != nullptr) ? anon_huge_kb_for(a.host, bytes) : 0;
        free_arm(a);
        printf("%-46s %9.1f %9.1f %9.1f %9.1f %9zu\n", a.name.c_str(),
               a.alloc_ms, a.pin_ms, a.touch_ms, a.free_ms, thp);
    }
    printf("\n");

    printf("== 2. bulk bandwidth (GB/s, best of %d) ==\n", reps);
    printf("%-46s | %-22s | %-22s\n", "", "H2D 256/16/1 MiB", "D2H 256/16/1 MiB");
    for (arm_kind k : kinds) {
        arm a;
        if (!make_arm(a, k, bytes, device)) { printf("%-46s FAILED\n", a.name.c_str()); continue; }
        double h2d[3], d2h[3];
        const size_t sizes[3] = { bytes, (size_t) 16 << 20, (size_t) 1 << 20 };
        for (int i = 0; i < 3; ++i) {
            const size_t sz = std::min(sizes[i], bytes);
            h2d[i] = bw_gbps(a, d, sz, s0, true,  reps);
            d2h[i] = bw_gbps(a, d, sz, s0, false, reps);
        }
        printf("%-46s | %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f\n", a.name.c_str(),
               h2d[0], h2d[1], h2d[2], d2h[0], d2h[1], d2h[2]);
        free_arm(a);
    }
    printf("\n");

    printf("== 3. per-copy latency (us; best of 3, synced per copy / 16-batch one sync) ==\n");
    {
        const double t = wall_ms();
        for (int r = 0; r < 200; ++r) CK(hipStreamSynchronize(s0));
        printf("baseline: empty sync() = %.1f us\n", (wall_ms() - t) / 200.0 * 1000.0);
        // wake the GPU clocks with a short burn before the latency sweep
        burn_probe<<<1024, 256, 0, s1>>>(scratch, 200000);
        CK(hipStreamSynchronize(s1));
    }
    printf("%-46s | %-24s | %-24s\n", "", "H2D 64KiB / 4KiB", "D2H 64KiB / 4KiB");
    for (arm_kind k : kinds) {
        arm a;
        if (!make_arm(a, k, bytes, device)) { printf("%-46s FAILED\n", a.name.c_str()); continue; }
        const size_t sz64 = (size_t) 64 << 10, sz4 = (size_t) 4 << 10;
        const int lat_reps = 200;
        printf("%-46s | %6.1f %6.1f (sync) / %5.1f %5.1f (batch) | %6.1f %6.1f (sync) / %5.1f %5.1f (batch)\n",
               a.name.c_str(),
               lat_sync_us(a, d, sz64, s0, true,  lat_reps), lat_sync_us(a, d, sz4, s0, true,  lat_reps),
               lat_batch_us(a, d, sz64, s0, true, 50),       lat_batch_us(a, d, sz4, s0, true,  50),
               lat_sync_us(a, d, sz64, s0, false, lat_reps), lat_sync_us(a, d, sz4, s0, false, lat_reps),
               lat_batch_us(a, d, sz64, s0, false, 50),      lat_batch_us(a, d, sz4, s0, false, 50));
        free_arm(a);
    }
    printf("\n");

    printf("== 4. concurrent with compute (%zu MiB each direction) ==\n", mib);
    for (arm_kind k : kinds) {
        arm a;
        if (!make_arm(a, k, bytes, device)) { printf("%-46s FAILED\n", a.name.c_str()); continue; }
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        for (int dir = 0; dir < 2; ++dir) {
            const char * why_not = nullptr;
            const bool h2d = dir == 0;
            const void * src = h2d ? host_ep(a) : (const void *) d;
            void *       dst = h2d ? (void *) d : host_ep_mut(a);
            const hipMemcpyKind ck = h2d ? a.h2d_kind : a.d2h_kind;
            // calibrate a burn kernel to ~the same duration as the copy
            int iters = 40000;
            double ms_copy = 0, ms_burn = 0;
            for (int tries = 0; tries < 16; ++tries) {
                const double tb = wall_ms();
                burn_probe<<<1024, 256, 0, s1>>>(scratch, iters);
                CK(hipStreamSynchronize(s1));
                ms_burn = wall_ms() - tb;
                bool cok = false;
                ms_copy = dir_copy_ms(a, d, bytes, s0, h2d, &cok);
                if (!cok) { why_not = "copy refused"; break; }
                if (ms_burn > ms_copy * 0.85 && ms_burn < ms_copy * 1.2) break;
                iters = (int) (iters * (ms_copy / std::max(ms_burn, 0.1)));
            }
            if (why_not != nullptr) {
                printf("%-46s %s | %s\n", a.name.c_str(), h2d ? "H2D" : "D2H", why_not);
                continue;
            }
            // measure burn alone at the exact final `iters` (calibration may have exited after
            // adjusting `iters` once more, leaving ms_burn from the previous count)
            {
                const double tb = wall_ms();
                burn_probe<<<1024, 256, 0, s1>>>(scratch, iters);
                CK(hipStreamSynchronize(s1));
                ms_burn = wall_ms() - tb;
            }
            const double w0 = wall_ms();
            if (hipEventRecord(e0, s0) != hipSuccess) { (void) hipGetLastError(); continue; }
            burn_probe<<<1024, 256, 0, s1>>>(scratch, iters);
            if (hipMemcpyAsync(dst, src, bytes, ck, s0) != hipSuccess) {
                (void) hipGetLastError();
                printf("%-46s %s | copy refused\n", a.name.c_str(), h2d ? "H2D" : "D2H");
                continue;
            }
            if (hipEventRecord(e1, s0) != hipSuccess) { (void) hipGetLastError(); continue; }
            CK(hipStreamSynchronize(s0));
            CK(hipStreamSynchronize(s1));
            const double wall = wall_ms() - w0;
            float mc = 0;
            CK(hipEventElapsedTime(&mc, e0, e1));
            printf("%-46s %s | copy under load %5.1f GB/s | wall %5.2f vs copy %5.2f + burn %5.2f -> %s\n",
                   a.name.c_str(), h2d ? "H2D" : "D2H",
                   (double) bytes / 1e9 / ((double) mc * 1e-3), wall, (double) mc, ms_burn,
                   wall < ((double) mc + ms_burn) * 0.7 ? "OVERLAPPED" :
                   wall > ((double) mc + ms_burn) * 0.9 ? "SERIALISED" : "PARTLY");
        }
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
        free_arm(a);
    }
    printf("\n");

    printf("== 5. in-place device kernel read of the backing (%zu MiB) ==\n", mib);
    for (arm_kind k : kinds) {
        arm a;
        if (!make_arm(a, k, bytes, device)) { printf("%-46s FAILED\n", a.name.c_str()); continue; }
        if (!a.device_alias || a.dev == nullptr) { printf("%-46s (no device alias)\n", a.name.c_str()); free_arm(a); continue; }
        double best = 1e18;
        for (int r = 0; r < 3; ++r) {
            const double t = wall_ms();
            read_probe<<<2048, 256, 0, s0>>>((const uint4 *) a.dev, bytes / 16, sink);
            CK(hipStreamSynchronize(s0));
            best = std::min(best, wall_ms() - t);
        }
        printf("%-46s read alone %5.1f GB/s\n", a.name.c_str(), (double) bytes / 1e9 / (best * 1e-3));
        free_arm(a);
    }

    (void) hipFree(d);
    (void) hipFree(scratch);
    (void) hipFree(sink);
    return 0;
}
