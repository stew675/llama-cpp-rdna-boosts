// hipalloc-trace.c -- attribute EVERY device/host-pinned allocation to the caller that caused it,
// including the ones the HIP libraries make for themselves (rocBLAS workspace, hipBLASLt/Tensile,
// MIOpen), which never pass through ggml's own allocation choke point.
//
// WHY this exists
// ---------------
// ggml's `ggml_cuda_device_malloc()` only sees the allocations llama.cpp asks for.  The VRAM that
// actually spikes during a long prefill is partly allocated *inside* the libraries (rocBLAS takes a
// workspace per handle and grows it per solution; hipBLASLt keeps its Tensile descriptors), so it is
// invisible to `GGML_CUDA_SLAB_STATS`, which reports sizes but never callers.  This interposer sits
// under every HIP/CUDA-driver allocation symbol, so the caller's stack is still live and can be
// recorded.  That is the part no existing census in the delivery can answer.
//
//   LD_PRELOAD=./hipalloc-trace.so HIPALLOC_TRACE_OUT=/tmp/alloc.tsv
//   HIPALLOC_TRACE_MIN_KIB=1024 HIPALLOC_TRACE_FREE_HZ=50
//   ./llama-cli -m model.gguf -p "..." ...
//
// Output is TSV, one record per line, written with write(2) to a pre-opened fd (no stdio, no malloc
// in the hook path):
//
//   #HIPALLOC-TRACE v1 <env summary>
//   A  <mono_ms> <epoch_ms> <op> <size_bytes> <ptr> <free_after_MiB> <tot_MiB> <tid> <frames>
//   F  <mono_ms> <epoch_ms> <free_MiB> <tot_MiB>            (the free-VRAM sampler, if enabled)
//   #END <n_allocs_logged> <n_total_alloc_calls>
//
// <frames> is "module+0xOFF|module+0xOFF|..." starting at the caller of the HIP entry point,
// innermost first, already skipping this .so.  OFFSET is relative to the module's load base, which is
// what `addr2line -f -C -e <module> 0xOFF` consumes (the build is a PIE/shared object with symbols;
// see symbolize.py).  A module that resolves to nothing prints "-".
//
// Not a delivery artifact: nothing here is compiled into llama.cpp and no gate reads it.

#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <pthread.h>
#include <sys/syscall.h>

// ---------------------------------------------------------------- configuration

static int      g_fd          = 2;      // stderr unless HIPALLOC_TRACE_OUT is set
static size_t   g_min_bytes   = 1024u * 1024u;
static int      g_frames      = 8;
static int      g_free_hz     = 0;      // sampler off by default: it perturbs a timing arm
static int      g_verbose_ops = 0;      // log free() as well (default: allocations only)
static int      g_log_info    = 0;      // log every hipMemGetInfo caller (HIPALLOC_TRACE_INFO=1)

static atomic_ullong g_n_logged     = 0;
static atomic_ullong g_n_alloc      = 0;
static atomic_llong  g_live_bytes   = 0;
static atomic_llong  g_peak_bytes   = 0;

static struct timespec g_t0;

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) (ts.tv_sec - g_t0.tv_sec) * 1000 + (ts.tv_nsec - g_t0.tv_nsec) / 1000000;
}

static long long epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// ---------------------------------------------------------------- symbolication (module+offset)

static uintptr_t   g_self_base = 0;     // this .so's load base, so its frames can be skipped
static char        g_self_path[512] = "";

static const char * mod_name(uintptr_t pc, uintptr_t * base_out) {
    Dl_info info;
    if (dladdr((void *) pc, &info) == 0 || info.dli_fbase == 0) {
        *base_out = 0;
        return "-";
    }
    *base_out = (uintptr_t) info.dli_fbase;
    if (info.dli_fname == 0) {
        return "-";
    }
    const char * s = strrchr(info.dli_fname, '/');
    return s ? s + 1 : info.dli_fname;
}

// "<mod>+0x<off>" per frame, caller-side first, this .so's own frames dropped.
static int frames_str(char * out, size_t cap) {
    void * pcs[64];
    int n = backtrace(pcs, (int) (sizeof(pcs) / sizeof(pcs[0])));
    if (n > (int) (sizeof(pcs) / sizeof(pcs[0]))) {
        n = (int) (sizeof(pcs) / sizeof(pcs[0]));
    }
    size_t used  = 0;
    int    kept  = 0;
    out[0] = 0;
    for (int i = 0; i < n && kept < g_frames; i++) {
        uintptr_t pc   = (uintptr_t) pcs[i];
        uintptr_t base = 0;
        const char * m = mod_name(pc, &base);
        if (m == (const char *) 0) {
            m = "-";
        }
        // drop this interposer's own frames (backtrace_log / the hook wrapper)
        if (g_self_base != 0 && base == g_self_base) {
            continue;
        }
        if (strcmp(m, "hipalloc-trace.so") == 0) {
            continue;
        }
        int w = snprintf(out + used, cap > used ? cap - used : 0, "%s%s+0x%lx",
                         kept == 0 ? "" : "|", m, (unsigned long) (pc - base));
        if (w <= 0) {
            break;
        }
        if ((size_t) w >= cap - used) {
            break;
        }
        used += (size_t) w;
        kept++;
    }
    return kept;
}

// ---------------------------------------------------------------- real symbols

typedef int   hipError_t;
typedef void * hipStream_t;
typedef void * hipMemGenericAllocationHandle_t;
typedef int   CUresult;
typedef unsigned long long CUdeviceptr;

typedef struct { void * p; size_t size; } alloc_rec_t;

static hipError_t (*real_hipMalloc)(void **, size_t)                                        = 0;
static hipError_t (*real_hipMallocManaged)(void **, size_t, unsigned int)                    = 0;
static hipError_t (*real_hipMallocPitch)(void **, size_t *, size_t, size_t)                  = 0;
static hipError_t (*real_hipMallocAsync)(void **, size_t, hipStream_t)                        = 0;
static hipError_t (*real_hipExtMallocWithFlags)(void **, size_t, unsigned int)                = 0;
static hipError_t (*real_hipHostMalloc)(void **, size_t, unsigned int)                        = 0;
static hipError_t (*real_hipMemCreate)(hipMemGenericAllocationHandle_t *, size_t, const void *, unsigned long long) = 0;
static hipError_t (*real_hipMemGetInfo)(size_t *, size_t *)                                  = 0;
static hipError_t (*real_hipSetDevice)(int)                                                   = 0;
static hipError_t (*real_hipGetDevice)(int *)                                                 = 0;
static hipError_t (*real_hipGetDeviceCount)(int *)                                            = 0;
static hipError_t (*real_hipFree)(void *)                                                    = 0;

static CUresult (*real_cuMemCreate)(void **, size_t, const void *, unsigned long long)        = 0;
static CUresult (*real_cuMemAlloc)(CUdeviceptr *, size_t)                                    = 0;
static CUresult (*real_cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int)                = 0;
static CUresult (*real_cuMemAllocPitch)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int) = 0;
static CUresult (*real_cuMemMap)(CUdeviceptr, size_t, size_t, void *, unsigned long long)     = 0;
static CUresult (*real_cuMemGetInfo)(size_t *, size_t *)                                      = 0;

static _Atomic int g_resolved = 0;

// Which device the calling thread has selected.  hipMemGetInfo (and the HIP allocation calls) act on the
// CURRENT device, so without this the per-device attribution is a guess on a multi-GPU box.
static __thread int  t_device       = 0;
static __thread int  t_device_known = 0;
static _Atomic int   g_n_devices    = 0;   // 0 = not enumerated yet

static void resolve_all(void) {
    if (atomic_load(&g_resolved) && real_hipMalloc != 0) {
        return;
    }
    real_hipMalloc             = (hipError_t (*)(void **, size_t))          dlsym(RTLD_NEXT, "hipMalloc");
    real_hipMallocManaged      = (hipError_t (*)(void **, size_t, unsigned int)) dlsym(RTLD_NEXT, "hipMallocManaged");
    real_hipMallocPitch        = (hipError_t (*)(void **, size_t *, size_t, size_t)) dlsym(RTLD_NEXT, "hipMallocPitch");
    real_hipMallocAsync        = (hipError_t (*)(void **, size_t, hipStream_t)) dlsym(RTLD_NEXT, "hipMallocAsync");
    real_hipExtMallocWithFlags = (hipError_t (*)(void **, size_t, unsigned int)) dlsym(RTLD_NEXT, "hipExtMallocWithFlags");
    real_hipHostMalloc         = (hipError_t (*)(void **, size_t, unsigned int)) dlsym(RTLD_NEXT, "hipHostMalloc");
    real_hipMemCreate          = (hipError_t (*)(hipMemGenericAllocationHandle_t *, size_t, const void *, unsigned long long)) dlsym(RTLD_NEXT, "hipMemCreate");
    real_hipMemGetInfo         = (hipError_t (*)(size_t *, size_t *))        dlsym(RTLD_NEXT, "hipMemGetInfo");
    real_hipFree               = (hipError_t (*)(void *))                    dlsym(RTLD_NEXT, "hipFree");
    real_hipSetDevice          = (hipError_t (*)(int))                       dlsym(RTLD_NEXT, "hipSetDevice");
    real_hipGetDevice          = (hipError_t (*)(int *))                     dlsym(RTLD_NEXT, "hipGetDevice");
    real_hipGetDeviceCount     = (hipError_t (*)(int *))                     dlsym(RTLD_NEXT, "hipGetDeviceCount");

    real_cuMemCreate           = (CUresult (*)(void **, size_t, const void *, unsigned long long)) dlsym(RTLD_NEXT, "cuMemCreate");
    real_cuMemAlloc            = (CUresult (*)(CUdeviceptr *, size_t))       dlsym(RTLD_NEXT, "cuMemAlloc");
    real_cuMemAllocManaged     = (CUresult (*)(CUdeviceptr *, size_t, unsigned int)) dlsym(RTLD_NEXT, "cuMemAllocManaged");
    real_cuMemAllocPitch       = (CUresult (*)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int)) dlsym(RTLD_NEXT, "cuMemAllocPitch");
    real_cuMemMap              = (CUresult (*)(CUdeviceptr, size_t, size_t, void *, unsigned long long)) dlsym(RTLD_NEXT, "cuMemMap");
    real_cuMemGetInfo          = (CUresult (*)(size_t *, size_t *))          dlsym(RTLD_NEXT, "cuMemGetInfo");

    // Only latch once the runtime a consumer actually links has been found: a constructor can run
    // before libamdhip64 is mapped, and a latched failure would turn into "every HIP call returns -1".
    atomic_store(&g_resolved, real_hipMalloc != 0 || real_cuMemAlloc != 0);
}

// ---------------------------------------------------------------- the recording path

static __thread int g_in_hook = 0;

static void emit(const char * buf, size_t len) {
    if (len == 0) {
        return;
    }
    ssize_t r = write(g_fd, buf, len);
    (void) r;
}

// One allocation event.  `size` is the request, `ok` says whether the call succeeded.
static void record(const char * op, size_t size, const void * ptr, int ok) {
    atomic_fetch_add(&g_n_alloc, 1);
    if (size < g_min_bytes) {
        return;
    }
    // free/total AFTER the call: the reading the run's own low-water mark is made of.  hipMemGetInfo
    // and cuMemGetInfo must be the REAL ones (calling our own hook would recurse).
    size_t free_b = 0, tot_b = 0;
    if (real_hipMemGetInfo != 0) {
        (void) real_hipMemGetInfo(&free_b, &tot_b);
    } else if (real_cuMemGetInfo != 0) {
        (void) real_cuMemGetInfo(&free_b, &tot_b);
    }

    char frames[4096];
    frames_str(frames, sizeof(frames));

    char line[4608];
    int n = snprintf(line, sizeof(line),
                     "A\t%lld\t%lld\t%s\t%zu\t%p\t%d\t%d\t%.1f\t%.1f\t%d.%d\t%s\n",
                     mono_ms(), epoch_ms(), op, size, ptr, ok, t_device,
                     (double) free_b / 1048576.0, (double) tot_b / 1048576.0,
                     (int) getpid(), (int) syscall(SYS_gettid), frames);
    if (n > 0) {
        emit(line, (size_t) n < sizeof(line) ? (size_t) n : sizeof(line));
    }
    atomic_fetch_add(&g_n_logged, 1);
}

static void account_live(size_t size) {
    long long v = atomic_fetch_add(&g_live_bytes, (long long) size) + (long long) size;
    long long p = atomic_load(&g_peak_bytes);
    while (v > p && !atomic_compare_exchange_weak(&g_peak_bytes, &p, v)) {
    }
}

// Each hook: resolve, call the REAL entry point, log.  `nested` keeps the log out of a re-entrant
// call (nothing we hook calls another hooked API today, but a library is free to start doing so) while
// still passing the call through -- returning an error there would corrupt the run being measured.
#define HOOK_ENTER()                                  \
    resolve_all();                                    \
    const int nested_ = g_in_hook;                    \
    g_in_hook = 1;

#define HOOK_EXIT() g_in_hook = nested_;

// ---------------------------------------------------------------- HIP runtime entry points

hipError_t hipMalloc(void ** ptr, size_t size) {
    HOOK_ENTER();
    hipError_t e = real_hipMalloc ? real_hipMalloc(ptr, size) : (hipError_t) -1;
    if (!nested_) {
        if (e == 0 && size >= g_min_bytes) {
            account_live(size);
        }
        record("hipMalloc", size, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipMallocManaged(void ** ptr, size_t size, unsigned int flags) {
    HOOK_ENTER();
    hipError_t e = real_hipMallocManaged ? real_hipMallocManaged(ptr, size, flags) : (hipError_t) -1;
    if (!nested_) {
        record("hipMallocManaged", size, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipMallocPitch(void ** ptr, size_t * pitch, size_t width, size_t height) {
    HOOK_ENTER();
    hipError_t e = real_hipMallocPitch ? real_hipMallocPitch(ptr, pitch, width, height) : (hipError_t) -1;
    if (!nested_) {
        record("hipMallocPitch", pitch ? *pitch * height : 0, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipMallocAsync(void ** ptr, size_t size, hipStream_t stream) {
    HOOK_ENTER();
    hipError_t e = real_hipMallocAsync ? real_hipMallocAsync(ptr, size, stream) : (hipError_t) -1;
    if (!nested_) {
        record("hipMallocAsync", size, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipExtMallocWithFlags(void ** ptr, size_t size, unsigned int flags) {
    HOOK_ENTER();
    hipError_t e = real_hipExtMallocWithFlags ? real_hipExtMallocWithFlags(ptr, size, flags) : (hipError_t) -1;
    if (!nested_) {
        record("hipExtMallocWithFlags", size, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipHostMalloc(void ** ptr, size_t size, unsigned int flags) {
    HOOK_ENTER();
    hipError_t e = real_hipHostMalloc ? real_hipHostMalloc(ptr, size, flags) : (hipError_t) -1;
    if (!nested_) {
        record("hipHostMalloc", size, ptr ? *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

// VMM: this is the allocation the driver actually backs a virtual mapping with, and it is what the
// delivery's workspace pool growth (cuMemCreate) and the expert arena (hipMemCreate) both use.
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t * handle, size_t size, const void * prop, unsigned long long flags) {
    HOOK_ENTER();
    hipError_t e = real_hipMemCreate ? real_hipMemCreate(handle, size, prop, flags) : (hipError_t) -1;
    if (!nested_) {
        record("hipMemCreate", size, handle ? (void *) *handle : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipFree(void * ptr) {
    HOOK_ENTER();
    hipError_t e = real_hipFree ? real_hipFree(ptr) : (hipError_t) 0;
    if (!nested_ && g_verbose_ops) {
        record("hipFree", 0, ptr, e == 0);
    }
    HOOK_EXIT();
    return e;
}

// Optional: log every free-VRAM query with its caller.  Kept off by default so existing audit traces are
// unchanged; `HIPALLOC_TRACE_INFO=1` turns it on.
hipError_t hipMemGetInfo(size_t * free, size_t * total) {
    HOOK_ENTER();
    hipError_t e = real_hipMemGetInfo ? real_hipMemGetInfo(free, total) : (hipError_t) -1;
    if (!nested_ && g_log_info) {
        char frames[4096];
        frames_str(frames, sizeof(frames));
        char line[4608];
        int n = snprintf(line, sizeof(line),
                         "I\t%lld\t%lld\t%d\t%.1f\t%.1f\t%d.%d\t%s\n",
                         mono_ms(), epoch_ms(), (int) e,
                         free ? (double) *free / 1048576.0 : -1.0,
                         total ? (double) *total / 1048576.0 : -1.0,
                         (int) getpid(), (int) syscall(SYS_gettid), frames);
        if (n > 0) {
            emit(line, (size_t) n < sizeof(line) ? (size_t) n : sizeof(line));
        }
    }
    HOOK_EXIT();
    return e;
}

// ---------------------------------------------------------------- CUDA driver entry points (HIP names them cu*)

CUresult cuMemAlloc(CUdeviceptr * ptr, size_t size) {
    HOOK_ENTER();
    CUresult e = real_cuMemAlloc ? real_cuMemAlloc(ptr, size) : (CUresult) -1;
    if (!nested_) {
        record("cuMemAlloc", size, ptr ? (void *) *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

CUresult cuMemAllocManaged(CUdeviceptr * ptr, size_t size, unsigned int flags) {
    HOOK_ENTER();
    CUresult e = real_cuMemAllocManaged ? real_cuMemAllocManaged(ptr, size, flags) : (CUresult) -1;
    if (!nested_) {
        record("cuMemAllocManaged", size, ptr ? (void *) *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

CUresult cuMemAllocPitch(CUdeviceptr * ptr, size_t * pitch, size_t width, size_t height, unsigned int elem) {
    HOOK_ENTER();
    CUresult e = real_cuMemAllocPitch ? real_cuMemAllocPitch(ptr, pitch, width, height, elem) : (CUresult) -1;
    if (!nested_) {
        record("cuMemAllocPitch", pitch ? *pitch * height : 0, ptr ? (void *) *ptr : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

CUresult cuMemCreate(void ** handle, size_t size, const void * prop, unsigned long long flags) {
    HOOK_ENTER();
    CUresult e = real_cuMemCreate ? real_cuMemCreate(handle, size, prop, flags) : (CUresult) -1;
    if (!nested_) {
        record("cuMemCreate", size, handle ? *handle : 0, e == 0);
    }
    HOOK_EXIT();
    return e;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, void * handle, unsigned long long flags) {
    HOOK_ENTER();
    CUresult e = real_cuMemMap ? real_cuMemMap(ptr, size, offset, handle, flags) : (CUresult) -1;
    if (!nested_) {
        record("cuMemMap", size, (void *) ptr, e == 0);
    }
    HOOK_EXIT();
    return e;
}

// The device selection is what every other HIP call acts on, so it is tracked rather than assumed.
hipError_t hipSetDevice(int device) {
    HOOK_ENTER();
    hipError_t e = real_hipSetDevice ? real_hipSetDevice(device) : (hipError_t) -1;
    if (e == 0) {
        t_device       = device;
        t_device_known = 1;
    }
    HOOK_EXIT();
    return e;
}

hipError_t hipGetDevice(int * device) {
    HOOK_ENTER();
    hipError_t e = real_hipGetDevice ? real_hipGetDevice(device) : (hipError_t) -1;
    if (e == 0 && device != 0 && !t_device_known) {
        t_device       = *device;
        t_device_known = 1;
    }
    HOOK_EXIT();
    return e;
}

// ---------------------------------------------------------------- the free-VRAM sampler

static void * sampler_main(void * arg) {
    (void) arg;
    const long long period_us = g_free_hz > 0 ? 1000000LL / g_free_hz : 0;
    if (period_us <= 0) {
        return 0;
    }
    // The constructor runs before libamdhip64 may be mapped (LD_PRELOAD is initialised first), so the
    // enumeration is retried until the runtime answers instead of silently sampling one device.
    for (int tries = 0; real_hipGetDeviceCount == 0 && tries < 600; tries++) {
        resolve_all();
        if (real_hipGetDeviceCount == 0) {
            struct timespec w = { 0, 20 * 1000 * 1000 };
            nanosleep(&w, 0);
        }
    }
    int n_dev = 1;
    if (real_hipGetDeviceCount != 0 && real_hipGetDeviceCount(&n_dev) != 0) {
        n_dev = 1;
    }
    if (n_dev < 1) {
        n_dev = 1;
    }
    if (n_dev > 32) {
        n_dev = 32;
    }
    atomic_store(&g_n_devices, n_dev);
    while (1) {
        for (int d = 0; d < n_dev; d++) {
            if (real_hipSetDevice != 0) {
                (void) real_hipSetDevice(d);
            }
            size_t free_b = 0, tot_b = 0;
            int ok = 0;
            if (real_hipMemGetInfo != 0 && real_hipMemGetInfo(&free_b, &tot_b) == 0) {
                ok = 1;
            } else if (real_cuMemGetInfo != 0 && real_cuMemGetInfo(&free_b, &tot_b) == 0) {
                ok = 1;
            }
            if (ok) {
                char line[256];
                int n = snprintf(line, sizeof(line), "F\t%lld\t%lld\t%d\t%.1f\t%.1f\n",
                                 mono_ms(), epoch_ms(), d, (double) free_b / 1048576.0,
                                 (double) tot_b / 1048576.0);
                if (n > 0) {
                    emit(line, (size_t) n);
                }
            }
        }
        struct timespec ts = { period_us / 1000000, (period_us % 1000000) * 1000 };
        nanosleep(&ts, 0);
    }
    return 0;
}

// ---------------------------------------------------------------- startup / teardown

static void warmup_backtrace(void) {
    void * pcs[8];
    (void) backtrace(pcs, 8);   // pulls libgcc's unwinder in before any hook can (it mallocs once)
}

__attribute__((constructor))
static void trace_init(void) {
    clock_gettime(CLOCK_MONOTONIC, &g_t0);

    Dl_info info;
    if (dladdr((void *) &trace_init, &info) != 0) {
        g_self_base = (uintptr_t) info.dli_fbase;
        if (info.dli_fname) {
            snprintf(g_self_path, sizeof(g_self_path), "%s", info.dli_fname);
        }
    }

    const char * out = getenv("HIPALLOC_TRACE_OUT");
    if (out && *out) {
        // O_APPEND: several writers (the free-VRAM sampler, a re-exec'd child) must never fight over
        // the file offset -- a non-append fd is where a line's head can be clobbered by another write.
        int fd = open(out, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd >= 0) {
            g_fd = fd;
        }
    }
    const char * v;
    if ((v = getenv("HIPALLOC_TRACE_MIN_KIB")) != 0) {
        long long kib = atoll(v);
        if (kib >= 0) {
            g_min_bytes = (size_t) kib * 1024u;
        }
    }
    if ((v = getenv("HIPALLOC_TRACE_FRAMES")) != 0) {
        int f = atoi(v);
        if (f >= 0 && f <= 32) {
            g_frames = f;
        }
    }
    if ((v = getenv("HIPALLOC_TRACE_FREE_HZ")) != 0) {
        int hz = atoi(v);
        if (hz >= 0 && hz <= 1000) {
            g_free_hz = hz;
        }
    }
    g_verbose_ops = getenv("HIPALLOC_TRACE_FREES") != 0;
    g_log_info    = getenv("HIPALLOC_TRACE_INFO") != 0;

    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "#HIPALLOC-TRACE v1 min_kib=%zu frames=%d free_hz=%d frees=%d self=%s pid=%d devs=labelled\n",
                     g_min_bytes / 1024u, g_frames, g_free_hz, g_verbose_ops,
                     g_self_path[0] ? g_self_path : "-", (int) getpid());
    if (n > 0) {
        emit(hdr, (size_t) n);
    }

    // getdents-free warm-up: resolve the HIP entry points once, off the hot path
    resolve_all();
    warmup_backtrace();

    if (g_free_hz > 0) {
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, sampler_main, 0) != 0) {
            char msg[] = "#HIPALLOC-TRACE sampler thread could not be created\n";
            emit(msg, sizeof(msg) - 1);
        }
        pthread_attr_destroy(&attr);
    }
}

__attribute__((destructor))
static void trace_fini(void) {
    char line[256];
    int n = snprintf(line, sizeof(line), "#END logged=%llu alloc_calls=%llu peak_live_MiB=%.1f\n",
                     (unsigned long long) atomic_load(&g_n_logged),
                     (unsigned long long) atomic_load(&g_n_alloc),
                     (double) atomic_load(&g_peak_bytes) / 1048576.0);
    if (n > 0) {
        emit(line, (size_t) n);
    }
}
