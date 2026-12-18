// Minimal "keeper" ingredient probe for archive/work/issue-556-mmproj-speed (issue #556).
// Runs one HIP/HSA initialisation ingredient, prints what it created (process VRAM/GTT
// footprint from /sys/class/kfd/kfd/proc/<pid>/), prints "READY" and sleeps.
//
//   g++ -O2 -D__HIP_PLATFORM_AMD__ -o /tmp/keeper keeper.cpp \
//       -I/opt/rocm-10.2.0-gfx120X/include -L/opt/rocm-10.2.0-gfx120X/lib \
//       -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -lamdhip64 -lhsa-runtime64
//
//   HIP_VISIBLE_DEVICES=0 /tmp/keeper <mode> [alloc_mib]
//
// modes:
//   init        hipInit only
//   getdev      hipInit + hipGetDeviceCount
//   setdev      getdev + hipSetDevice(0)
//   stream      setdev + hipStreamCreate (kept alive, no allocation)
//   streamdet   setdev + hipStreamCreate + hipStreamDestroy (kept alive)
//   malloc1free setdev + hipMalloc(1MiB) + hipFree (no memset)
//   memset1free setdev + hipMalloc(1MiB) + hipMemset + hipFree
//   alloc       setdev + hipMalloc(alloc_mib, default 1) + hipMemset + keep
//   allocfree   setdev + hipMalloc(alloc_mib) + hipMemset + hipFree + keep
//   ctxtest     hipCtxCreate/hipCtxSetCurrent + hipStreamCreate
//   hsa         hsa_init only
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <fcntl.h>

static void dump_proc(const char * tag) {
    char base[256];
    snprintf(base, sizeof(base), "/sys/class/kfd/kfd/proc/%d", (int) getpid());
    DIR * d = opendir(base);
    if (! d) { printf("%s: no kfd proc dir\n", tag); return; }
    struct dirent * e;
    std::vector<std::string> names;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        names.push_back(e->d_name);
    }
    closedir(d);
    for (const auto & n : names) {
        std::string p = std::string(base) + "/" + n;
        struct stat st;
        if (stat(p.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            // queues dir: list entries
            DIR * q = opendir(p.c_str());
            int cnt = 0;
            if (q) {
                struct dirent * qe;
                while ((qe = readdir(q))) if (qe->d_name[0] != '.') {
                    std::string qp = p + "/" + qe->d_name;
                    FILE * f = fopen(qp.c_str(), "r");
                    char buf[256] = "";
                    if (f) { if (! fgets(buf, sizeof(buf), f)) buf[0] = 0; fclose(f); }
                    for (char * c = buf; *c; c++) if (*c == '\n') *c = 0;
                    printf("%s: %s/%s=%s\n", tag, n.c_str(), qe->d_name, buf);
                    cnt++;
                }
                closedir(q);
            }
            printf("%s: %s/ (dir, %d entries)\n", tag, n.c_str(), cnt);
        } else if (S_ISREG(st.st_mode)) {
            FILE * f = fopen(p.c_str(), "r");
            char buf[512] = "";
            if (f) { size_t r = fread(buf, 1, sizeof(buf) - 1, f); buf[r] = 0; fclose(f); }
            for (char * c = buf; *c; c++) if (*c == '\n' || *c == '\r') *c = ' ';
            printf("%s: %s=%s\n", tag, n.c_str(), buf);
        }
    }
}

static void meminfo(const char * tag, int dev) {
    size_t fr = 0, tot = 0;
    hipError_t e = hipMemGetInfo(&fr, &tot);
    printf("%s: hipMemGetInfo e=%d free=%zu MiB total=%zu MiB\n",
           tag, (int) e, fr >> 20, tot >> 20);
    (void) dev;
}

int main(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "init";
    size_t mb = argc > 2 ? (size_t) atoll(argv[2]) : 1;
    const int sleep_s = getenv("KEEPER_SLEEP_S") ? atoi(getenv("KEEPER_SLEEP_S")) : 120;
    const bool do_memset = !(getenv("KEEPER_NOMEMSET") && atoi(getenv("KEEPER_NOMEMSET")));
    const bool do_free = strstr(mode, "free") != nullptr;
    int dev = 0;
    int n = 0;
    hipError_t e = hipSuccess;
    hipStream_t s = nullptr;
    void * p = nullptr;

    if (strcmp(mode, "noop") == 0) {
        printf("mode=noop pid=%d\n", (int) getpid());
        printf("READY\n"); fflush(stdout);
        sleep((unsigned) sleep_s);
        return 0;
    }
    if (strcmp(mode, "kfdopen") == 0) {
        int fd1 = open("/dev/kfd", O_RDWR);
        int fd2 = open("/dev/dri/renderD128", O_RDWR);
        int fd3 = open("/dev/dri/renderD129", O_RDWR);
        printf("mode=kfdopen pid=%d fds=%d,%d,%d\n", (int) getpid(), fd1, fd2, fd3);
        printf("READY\n"); fflush(stdout);
        sleep((unsigned) sleep_s);
        return 0;
    }
    if (strcmp(mode, "hsa") == 0) {
        hsa_status_t hs = hsa_init();
        printf("hsa_init status=%d\n", (int) hs);
        printf("READY\n"); fflush(stdout);
        dump_proc("kfd");
        sleep((unsigned) sleep_s);
        return 0;
    }
    if (strcmp(mode, "bare_init") == 0 || strcmp(mode, "bare_setdev") == 0 ||
        strcmp(mode, "bare_getdev") == 0) {
        e = hipInit(0);
        if (strcmp(mode, "bare_getdev") == 0) e = hipGetDeviceCount(&n);
        if (strcmp(mode, "bare_setdev") == 0) e = hipSetDevice(0);
        printf("mode=%s pid=%d e=%d\n", mode, (int) getpid(), (int) e);
        printf("READY\n"); fflush(stdout);
        sleep((unsigned) sleep_s);
        return 0;
    }

    if (strcmp(mode, "init") != 0) {
        if (strcmp(mode, "ctxtest") == 0) {
            (void) hipInit(0);
            (void) hipGetDeviceCount(&n);
            hipCtx_t ctx = nullptr;
            e = hipCtxCreate(&ctx, 0, 0);
            printf("hipCtxCreate e=%d ctx=%p\n", (int) e, (void *) ctx);
            e = hipCtxSetCurrent(ctx);
            printf("hipCtxSetCurrent e=%d\n", (int) e);
        } else {
            e = hipInit(0);
            if (strcmp(mode, "getdev") != 0 && strcmp(mode, "setdev") != 0 &&
                strcmp(mode, "hipsetonly") != 0 &&
                strcmp(mode, "stream") != 0 && strcmp(mode, "streamdet") != 0 &&
                strcmp(mode, "malloc1free") != 0 && strcmp(mode, "memset1free") != 0 &&
                strcmp(mode, "alloc") != 0 && strcmp(mode, "allocfree") != 0) {
                fprintf(stderr, "unknown mode %s\n", mode);
                return 2;
            }
            if (strcmp(mode, "getdev") == 0) {
                e = hipGetDeviceCount(&n);
            } else if (strcmp(mode, "hipsetonly") == 0) {
                e = hipSetDevice(dev);
            } else {
                e = hipGetDeviceCount(&n);
                if (e == hipSuccess) e = hipSetDevice(dev);
                if (e != hipSuccess) printf("setup e=%d\n", (int) e);
            }
        }
    } else {
        e = hipInit(0);
    }
    printf("mode=%s pid=%d e=%d ndev=%d\n", mode, (int) getpid(), (int) e, n);

    if (strcmp(mode, "stream") == 0) {
        e = hipStreamCreate(&s);
        printf("hipStreamCreate e=%d s=%p\n", (int) e, (void *) s);
    } else if (strcmp(mode, "streamdet") == 0) {
        e = hipStreamCreate(&s);
        printf("hipStreamCreate e=%d s=%p\n", (int) e, (void *) s);
        if (e == hipSuccess) e = hipStreamDestroy(s);
        printf("hipStreamDestroy e=%d\n", (int) e);
    } else if (strcmp(mode, "ctxtest") == 0) {
        e = hipStreamCreate(&s);
        printf("hipStreamCreate e=%d s=%p\n", (int) e, (void *) s);
    } else if (strcmp(mode, "malloc1free") == 0 || strcmp(mode, "memset1free") == 0 ||
               strcmp(mode, "allocfree") == 0) {
        size_t bytes = (strcmp(mode, "malloc1free") == 0 || strcmp(mode, "memset1free") == 0)
                           ? (size_t) 1 << 20 : mb << 20;
        e = hipMalloc(&p, bytes);
        printf("hipMalloc(%zu MiB) e=%d p=%p\n", bytes >> 20, (int) e, p);
        if (e == hipSuccess && do_memset && strcmp(mode, "malloc1free") != 0) {
            e = hipMemset(p, 1, bytes);
            printf("hipMemset e=%d\n", (int) e);
            e = hipDeviceSynchronize();
            printf("hipDeviceSynchronize e=%d\n", (int) e);
        }
        if (e == hipSuccess && p) {
            e = hipFree(p);
            printf("hipFree e=%d\n", (int) e);
            p = nullptr;
        }
    } else if (strcmp(mode, "alloc") == 0) {
        size_t bytes = mb << 20;
        e = hipMalloc(&p, bytes);
        printf("hipMalloc(%zu MiB) e=%d p=%p\n", mb, (int) e, p);
        if (e == hipSuccess && do_memset) {
            e = hipMemset(p, 1, bytes);
            printf("hipMemset e=%d\n", (int) e);
            e = hipDeviceSynchronize();
            printf("hipDeviceSynchronize e=%d\n", (int) e);
        }
    }
    meminfo("mem", dev);
    dump_proc("kfd");
    printf("holding mode=%s p=%p s=%p\n", mode, p, (void *) s);
    printf("READY\n");
    fflush(stdout);
    sleep((unsigned) sleep_s);
    return 0;
}
