// allocprobe: which HOST backing does a streamed-tensor transport want?
//
// The KV window's spill is created with `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST)` (a CUDA-VMM host-location
// handle, because the region has to `cuMemMap` it into the KV's own VA).  The expert pool's pinned tier is a
// different object entirely: an anonymous `mmap` + `MADV_HUGEPAGE` range pinned with `cudaHostRegister`
// (`MOE_HOST_POOL_ALLOC=thp`, the default), with `cudaHostAlloc(Portable|Mapped)` and `cudaMallocHost` kept as
// the A/B arms.  Those are different driver objects with different page sizes, and the delivery has already
// measured that the same transfer costs very different wall time on them.
//
// So before building an overlapped KV transport, measure the transport's own substrate.  For each host
// allocation kind:
//
//   * H2D copy rate, 256 MiB          (the coarse DMA a prefetch would issue)
//   * H2D copy rate, 16 MiB           (the coalescing target in the campaign's 4 amendment 2)
//   * H2D copy rate, 1 MiB
//   * H2D copy latency, 64 KiB        (per-descriptor overhead: how many DMA runs a layer's spill can afford)
//   * in-place device read rate       (the delivery's CURRENT path: the attention kernel reads the mapping)
//   * H2D copy + compute concurrently (does the copy engine overlap, and at what rate)
//
// build: hipcc --offload-arch=gfx1201 -O3 -o allocprobe allocprobe.cpp
// run  : HIP_VISIBLE_DEVICES=0 ./allocprobe [-m MiB]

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

enum arm_kind { ARM_HOSTMALLOC, ARM_MMAP_THP, ARM_VMM_HOST, ARM_PAGEABLE };

struct arm {
    std::string     name;
    arm_kind        kind    = ARM_PAGEABLE;
    char *          host    = nullptr;   // host-visible address (host fill / plain copy source)
    void *          dev     = nullptr;   // address the DEVICE uses (in-place read, copy source)
    size_t          bytes   = 0;
    bool            pinned  = false;     // pinned -> a real pinned DMA
    bool            device_alias = false;// `dev` is a device address (in-place read is legal)
    hipMemcpyKind   copy_kind = hipMemcpyHostToDevice;

    void *          vmm_va   = nullptr;
    hipMemGenericAllocationHandle_t vmm_handle = 0;
    void *          mmap_base = nullptr;
    bool            registered = false;
};

static void fill_arm(arm & a) {
    switch (a.kind) {
        case ARM_VMM_HOST: {
            // a host-location VMM mapping is reachable from the DEVICE; the host cannot deref the VA.  Fill it
            // with a device memset, exactly as `ggml_cuda_vmm_region_ensure_span` does after a map.
            CK(hipMemset(a.vmm_va, 0x5a, a.bytes));
            break;
        }
        default:
            memset(a.host, 0x5a, a.bytes);
            break;
    }
    CK(hipDeviceSynchronize());
}

static arm make_hostmalloc(size_t bytes, unsigned flags, const char * name) {
    arm a; a.name = name; a.bytes = bytes; a.kind = ARM_HOSTMALLOC;
    CK(hipHostMalloc((void **) &a.host, bytes, flags));
    a.pinned = true;
    void * d = nullptr;
    if ((flags & hipHostMallocMapped) &&
        hipHostGetDevicePointer(&d, a.host, 0) == hipSuccess && d != nullptr) {
        a.dev = d;
        a.device_alias = true;
    } else {
        (void) hipGetLastError();
        a.dev = a.host;
        a.device_alias = (flags & hipHostMallocMapped) != 0;   // UVA: the host pointer IS the device address
    }
    fill_arm(a);
    return a;
}

static arm make_mmap_thp(size_t bytes) {
    arm a; a.name = "mmap+THP+hipHostRegister (expert pool default)"; a.bytes = bytes; a.kind = ARM_MMAP_THP;
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
    (void) madvise(p, bytes, MADV_HUGEPAGE);
    if (hipHostRegister(p, bytes, hipHostRegisterPortable | hipHostRegisterMapped) != hipSuccess) {
        fprintf(stderr, "hipHostRegister refused\n"); exit(1);
    }
    a.mmap_base = p; a.registered = true; a.host = (char *) p; a.pinned = true;
    void * d = nullptr;
    if (hipHostGetDevicePointer(&d, p, 0) != hipSuccess || d == nullptr) { (void) hipGetLastError(); d = p; }
    a.dev = d; a.device_alias = true;
    fill_arm(a);
    return a;
}

static arm make_vmm_host(size_t bytes, int device) {
    arm a; a.name = "hipMemCreate(location=HOST)  <- the KV region's spill"; a.bytes = bytes; a.kind = ARM_VMM_HOST;
    hipMemAllocationProp prop = {};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeHost;
    prop.location.id   = 0;
    void * va = nullptr;
    CK(hipMemAddressReserve(&va, bytes, 0, nullptr, 0));
    CK(hipMemCreate(&a.vmm_handle, bytes, &prop, 0));
    CK(hipMemMap(va, bytes, 0, a.vmm_handle, 0));
    hipMemAccessDesc desc = {};
    desc.location.type = hipMemLocationTypeDevice;
    desc.location.id   = device;
    desc.flags         = hipMemAccessFlagsProtReadWrite;
    CK(hipMemSetAccess(va, bytes, &desc, 1));
    a.vmm_va = va; a.host = nullptr; a.dev = va; a.pinned = true; a.device_alias = true;
    // a host-location mapping read by the DEVICE is a D2D copy from the driver's point of view
    a.copy_kind = hipMemcpyDeviceToDevice;
    fill_arm(a);
    return a;
}

static arm make_pageable(size_t bytes) {
    arm a; a.name = "pageable malloc (reference: the driver bounces)"; a.bytes = bytes; a.kind = ARM_PAGEABLE;
    a.host = (char *) malloc(bytes); a.dev = a.host; a.pinned = false; a.device_alias = false;
    fill_arm(a);
    return a;
}

static void free_arm(arm & a) {
    if (a.vmm_va != nullptr) {
        (void) hipMemUnmap(a.vmm_va, a.bytes);
        (void) hipMemAddressFree(a.vmm_va, a.bytes);
        if (a.vmm_handle) { (void) hipMemRelease(a.vmm_handle); }
        return;
    }
    if (a.mmap_base != nullptr) {
        if (a.registered) { (void) hipHostUnregister(a.mmap_base); }
        munmap(a.mmap_base, a.bytes);
        return;
    }
    if (!a.pinned) { free(a.host); return; }
    (void) hipFreeHost(a.host);
}

static double copy_once(arm & a, void * dst, size_t sz, hipStream_t s, hipError_t * err) {
    const double t = wall_ms();
    *err = hipMemcpyAsync(dst, a.dev, sz, a.copy_kind, s);
    if (*err == hipSuccess) { *err = hipStreamSynchronize(s); }
    return wall_ms() - t;
}

int main(int argc, char ** argv) {
    size_t mib = 256;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) { mib = (size_t) atoi(argv[++i]); }
    }
    int device = 0;
    CK(hipSetDevice(device));
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, device));
    printf("device %d: %s (%s), L2 %.1f MiB\n\n", device, prop.name, prop.gcnArchName, prop.l2CacheSize/1048576.0);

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

    std::vector<arm> arms;
    fprintf(stderr, "alloc arms...\n");
    {
        fprintf(stderr, " -> A hipHostMalloc(Portable|Mapped)\n");
        arms.push_back(make_hostmalloc(bytes, hipHostMallocMapped | hipHostMallocPortable,
                                       "hipHostMalloc(Portable|Mapped)  (pool arm 'portable')"));
        fprintf(stderr, " -> B hipMallocHost (plain)\n");
        arms.push_back(make_hostmalloc(bytes, 0, "hipMallocHost (plain, pool arm 'plain')"));
        fprintf(stderr, " -> C mmap+THP+register\n");
        arms.push_back(make_mmap_thp(bytes));
        fprintf(stderr, " -> D hipMemCreate(HOST)\n");
        arms.push_back(make_vmm_host(bytes, device));
        fprintf(stderr, " -> E pageable\n");
        arms.push_back(make_pageable(bytes));
    }

    printf("%-52s %10s %10s %10s %10s %10s\n",
           "host backing", "copy 256MiB", "copy 16MiB", "copy 1MiB", "copy 64KiB", "in-place");
    printf("%-52s %10s %10s %10s %10s %10s\n", "", "GB/s", "GB/s", "GB/s", "us (lat)", "GB/s");

    for (arm & a : arms) {
        double gb[4] = {0, 0, 0, 0};
        const size_t sizes[4] = { bytes, (size_t) 16 << 20, (size_t) 1 << 20, (size_t) 64 << 10 };
        double lat_us = 0;
        bool   ok = true;
        const char * note = "";
        for (int k = 0; k < 4; ++k) {
            const size_t sz = sizes[k] < bytes ? sizes[k] : bytes;
            (void) hipDeviceSynchronize();
            hipError_t err = hipSuccess;
            (void) copy_once(a, d, sz, s0, &err);
            if (err != hipSuccess) { ok = false; note = hipGetErrorString(err); break; }
            if (k == 3) {
                const double t0 = wall_ms();
                for (int r = 0; r < 64; ++r) { (void) copy_once(a, d, sz, s0, &err); }
                lat_us = (wall_ms() - t0) / 64.0 * 1000.0;
                gb[3] = lat_us;
            } else {
                const double ms2 = copy_once(a, d, sz, s0, &err);
                gb[k] = (double) sz / 1e9 / (ms2 * 1e-3);
            }
        }
        if (!ok) { printf("%-52s   copy refused: %s\n", a.name.c_str(), note); continue; }
        double read = 0.0;
        if (a.device_alias) {
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                const double t = wall_ms();
                read_probe<<<2048, 256, 0, s0>>>((const uint4 *) a.dev, bytes/16, sink);
                (void) hipStreamSynchronize(s0);
                best = std::min(best, wall_ms() - t);
            }
            read = (double) bytes / 1e9 / (best * 1e-3);
        }
        printf("%-52s %10.2f %10.2f %10.2f %10.1f %10.2f\n",
               a.name.c_str(), gb[0], gb[1], gb[2], gb[3], read);
        fflush(stdout);
    }

    printf("\ncopy + compute concurrently (is the copy hidden?)\n");
    for (arm & a : arms) {
        int iters = 40000;
        double ms_copy = 0, ms_burn = 0;
        for (int tries = 0; tries < 8; ++tries) {
            const double t = wall_ms();
            burn_probe<<<1024, 256, 0, s1>>>(scratch, iters);
            (void) hipStreamSynchronize(s1);
            ms_burn = wall_ms() - t;
            hipError_t err = hipSuccess;
            ms_copy = copy_once(a, d, bytes, s0, &err);
            if (err != hipSuccess) { ms_copy = -1; break; }
            if (ms_burn > ms_copy*0.85 && ms_burn < ms_copy*1.2) { break; }
            iters = (int) (iters * (ms_copy / std::max(ms_burn, 0.1)));
        }
        if (ms_copy < 0) { continue; }
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        const double w0 = wall_ms();
        CK(hipEventRecord(e0, s0));
        burn_probe<<<1024, 256, 0, s1>>>(scratch, iters);
        (void) hipMemcpyAsync(d, a.dev, bytes, a.copy_kind, s0);
        CK(hipEventRecord(e1, s0));
        CK(hipStreamSynchronize(s0));
        CK(hipStreamSynchronize(s1));
        const double wall = wall_ms() - w0;
        float ms_c = 0;
        CK(hipEventElapsedTime(&ms_c, e0, e1));
        printf("  %-50s wall %6.2f | copy %6.2f + burn %6.2f = %6.2f -> %-9s (copy %5.1f GB/s)\n",
               a.name.c_str(), wall, (double) ms_c, ms_burn, (double) ms_c + ms_burn,
               wall < ((double) ms_c + ms_burn)*0.7 ? "OVERLAPPED" :
               wall > ((double) ms_c + ms_burn)*0.9 ? "SERIALISED" : "PARTLY",
               (double) bytes / 1e9 / ((double) ms_c * 1e-3));
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
        fflush(stdout);
    }

    for (arm & a : arms) { free_arm(a); }
    return 0;
}
